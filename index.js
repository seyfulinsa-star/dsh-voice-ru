/** Local Russian dictation provider for the DSH voice input UI, backed by GigaAM v3 CTC (ONNX via sherpa-onnx). */
import { spawn } from 'node:child_process'
import { createHash } from 'node:crypto'
import fs from 'node:fs'
import fsp from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

export const name = 'voice-ru'
export const inject = ['speechToText']

/** Registered identity of this provider; the speech service resolves it by this exact id. */
const PROVIDER_ID = 'gigaam-ru'
/** Child process that owns the ONNX runtime, so inference never blocks the Host event loop. */
const WORKER_PATH = fileURLToPath(new URL('./worker.js', import.meta.url))
/** Pinned model release; the size and hash are checked before the runtime loads it. */
const MODEL = {
  repo: 'csukuangfj/sherpa-onnx-nemo-ctc-punct-giga-am-v3-russian-2025-12-16',
  files: [
    { remote: 'model.int8.onnx', local: 'gigaam-v3-ctc-punct.int8.onnx', bytes: 224893661,
      sha256: 'd5fea8df94263c285e54b21e5774b707c707192d3bdbeffd7b1eb07fb6743b35' },
    { remote: 'tokens.txt', local: 'gigaam-v3-ctc-punct-tokens.txt', bytes: 2007 },
  ],
}
/** Origins offered to the preparation card; both serve the same repository paths. */
const SOURCES = ['https://huggingface.co', 'https://hf-mirror.com']
/** Ordered preparation steps shown by the voice settings card. */
const STEP_KINDS = ['check', 'model', 'verify', 'load']

function integer(value, minimum, maximum, fallback) {
  const parsed = typeof value === 'number' ? value : Number.parseInt(String(value ?? ''), 10)
  return Number.isFinite(parsed) ? Math.min(maximum, Math.max(minimum, Math.trunc(parsed))) : fallback
}

/** Read the plugin row configuration without a schema dependency. */
function readConfig(config) {
  const home = process.env.DSH_HOME ?? path.join(os.homedir(), '.dsh')
  const raw = typeof config?.dataRoot === 'string' && config.dataRoot.trim() !== '' ? config.dataRoot : path.join(home, 'speech-to-text', 'gigaam-ru')
  return {
    dataRoot: path.resolve(raw),
    threads: integer(config?.threads, 1, 32, Math.max(1, Math.min(4, os.cpus().length))),
    idleTimeoutMs: integer(config?.idleTimeoutMs, 0, 3_600_000, 300_000),
    readinessTimeoutMs: integer(config?.readinessTimeoutMs, 1_000, 900_000, 180_000),
    sources: SOURCES,
  }
}

/** Download failure carrying the safe diagnostics the preparation card localizes. */
class DownloadError extends Error {
  constructor(message, download) {
    super(message)
    this.download = download
  }
}

function downloadReason(error) {
  const code = typeof error?.code === 'string' ? error.code : ''
  if (code === 'ENOSPC') return 'storage'
  if (code === 'ENOTFOUND' || code === 'EAI_AGAIN') return 'dns'
  if (code === 'ETIMEDOUT' || code === 'UND_ERR_CONNECT_TIMEOUT' || code === 'UND_ERR_HEADERS_TIMEOUT') return 'timeout'
  if (code === 'CERT_HAS_EXPIRED' || code === 'UNABLE_TO_VERIFY_LEAF_SIGNATURE' || code === 'DEPTH_ZERO_SELF_SIGNED_CERT') return 'certificate'
  if (code === 'UND_ERR_SOCKET' || code === 'ECONNRESET' || code === 'ECONNREFUSED') return 'network'
  return 'unknown'
}

/** Hash a file without loading it into memory. */
async function sha256File(file) {
  const hash = createHash('sha256')
  await new Promise((resolve, reject) => {
    const stream = fs.createReadStream(file)
    stream.on('error', reject)
    stream.on('data', (chunk) => hash.update(chunk))
    stream.on('end', resolve)
  })
  return hash.digest('hex')
}

/** Reject when a promise does not settle inside the budget. */
function withTimeout(promise, milliseconds, message) {
  let timer
  const timeout = new Promise((_resolve, reject) => {
    timer = setTimeout(() => reject(new Error(message)), milliseconds)
    timer.unref?.()
  })
  return Promise.race([promise, timeout]).finally(() => { clearTimeout(timer) })
}

/** Build the ordered step list for one preparation snapshot. */
function stepsFor(statuses) {
  return STEP_KINDS.map((kind) => {
    const status = statuses[kind] ?? 'pending'
    return status === 'running' ? { kind, status, startedAt: Date.now() } : { kind, status }
  })
}

/** Stream one model file into place, reporting bounded download progress. */
async function writeChunk(sink, chunk) {
  if (sink.write(chunk)) return
  await new Promise((resolve, reject) => {
    sink.once('drain', resolve)
    sink.once('error', reject)
  })
}

/**
 * Recognize one complete 16 kHz mono PCM16 WAV in a child process with the pinned ONNX model.
 * @param config - resolved plugin configuration.
 * @param onExit - invoked when the child disappears outside `kill()`.
 */
class RecognitionWorker {
  #child
  #pending = new Map()
  #buffer = ''
  #stderr = ''
  #nextId = 1
  #closed = false
  #ready
  #resolveReady
  #rejectReady

  constructor(config, onExit) {
    const paths = {
      model: path.join(config.dataRoot, MODEL.files[0].local),
      tokens: path.join(config.dataRoot, MODEL.files[1].local),
    }
    this.#ready = new Promise((resolve, reject) => { this.#resolveReady = resolve; this.#rejectReady = reject })
    this.#ready.catch(() => {})
    this.#child = spawn(process.execPath, [WORKER_PATH, JSON.stringify({ ...paths, threads: config.threads })], {
      cwd: config.dataRoot,
      env: { ...process.env, ELECTRON_RUN_AS_NODE: '1' },
      stdio: ['pipe', 'pipe', 'pipe'],
      windowsHide: true,
    })
    this.#child.stdout.setEncoding('utf8')
    this.#child.stdout.on('data', (chunk) => { this.#consume(chunk) })
    this.#child.stderr.setEncoding('utf8')
    this.#child.stderr.on('data', (chunk) => { this.#stderr = (this.#stderr + chunk).slice(-4_000) })
    this.#child.stdin.on('error', () => {})
    this.#child.on('error', (error) => {
      this.#rejectReady(error)
      this.#failAll(error)
    })
    this.#child.on('exit', (code, signal) => {
      const unexpected = !this.#closed
      const detail = this.#stderr.trim()
      const error = new Error(`Speech worker exited (${signal ?? code})${detail ? `: ${detail}` : ''}`)
      this.#rejectReady(error)
      this.#failAll(error)
      if (unexpected) onExit?.()
    })
  }

  /** @returns the readiness promise settled by the child's first protocol line. */
  get ready() { return this.#ready }

  /** @returns the last captured stderr text, truncated. */
  get diagnostics() { return this.#stderr.trim() }

  /** @returns whether the child still accepts work. */
  get alive() { return !this.#closed && this.#child.exitCode === null && this.#child.signalCode === null }

  #consume(chunk) {
    this.#buffer += chunk
    for (;;) {
      const end = this.#buffer.indexOf('\n')
      if (end < 0) return
      const line = this.#buffer.slice(0, end)
      this.#buffer = this.#buffer.slice(end + 1)
      if (line.trim() === '') continue
      let message
      try { message = JSON.parse(line) } catch { continue }
      if (message.ready === true) { this.#resolveReady(); continue }
      if (message.fatal !== undefined) { this.#rejectReady(new Error(String(message.fatal))); this.#failAll(new Error(String(message.fatal))); continue }
      const entry = this.#pending.get(message.id)
      if (entry === undefined) continue
      this.#pending.delete(message.id)
      if (message.error !== undefined) entry.reject(new Error(String(message.error)))
      else entry.resolve(message)
    }
  }

  #failAll(error) {
    const pending = [...this.#pending.values()]
    this.#pending.clear()
    for (const entry of pending) entry.reject(error)
    this.#closed = true
  }

  /**
   * Queue one recording; the worker answers with recognized text and timings.
   * @param payload - base64 audio with an explicit language tag.
   * @param signal - caller cancellation; aborts the child so a running decode cannot outlive it.
   */
  request(payload, signal) {
    return new Promise((resolve, reject) => {
      if (!this.alive) { reject(new Error(`Speech worker is unavailable${this.#stderr ? `: ${this.#stderr}` : ''}`)); return }
      const id = this.#nextId++
      const abort = () => {
        this.#pending.delete(id)
        this.kill()
        reject(signal.reason instanceof Error ? signal.reason : new Error('Speech transcription cancelled'))
      }
      signal.addEventListener('abort', abort, { once: true })
      this.#pending.set(id, {
        resolve: (message) => { signal.removeEventListener('abort', abort); resolve(message) },
        reject: (error) => { signal.removeEventListener('abort', abort); reject(error) },
      })
      this.#child.stdin.write(`${JSON.stringify({ id, ...payload })}\n`)
    })
  }

  /** Terminate the child and reject everything still queued. */
  kill() {
    if (this.#closed) return
    this.#closed = true
    this.#failAll(new Error('Speech worker stopped'))
    try { this.#child.kill() } catch {}
  }
}

export function apply(ctx, rawConfig) {
  const config = readConfig(rawConfig)

  let worker
  let starting
  let idleTimer
  let preparing
  let state = { phase: 'unprepared', steps: stepsFor({}) }
  const listeners = new Set()

  const publish = (next) => {
    state = next
    for (const listener of listeners) listener()
  }

  const stopWorker = () => {
    clearTimeout(idleTimer)
    idleTimer = undefined
    const current = worker
    worker = undefined
    current?.kill()
  }

  const scheduleIdleStop = () => {
    clearTimeout(idleTimer)
    if (config.idleTimeoutMs <= 0) return
    idleTimer = setTimeout(() => {
      if (state.phase !== 'ready') return
      stopWorker()
      publish({ ...state, phase: 'standby' })
    }, config.idleTimeoutMs)
    idleTimer.unref?.()
  }

  const startWorker = async () => {
    if (worker?.alive) return worker
    if (starting !== undefined) return await starting
    starting = (async () => {
      await fsp.mkdir(config.dataRoot, { recursive: true })
      if (state.phase !== 'ready') publish({ ...state, phase: 'waking' })
      let created
      created = new RecognitionWorker(config, () => {
        if (worker !== created) return
        worker = undefined
        if (state.phase === 'ready') publish({ ...state, phase: 'standby' })
      })
      try {
        await withTimeout(created.ready, config.readinessTimeoutMs, 'Speech worker readiness timed out')
      } catch (error) {
        created.kill()
        const message = error instanceof Error ? error.message : String(error)
        publish({ ...state, phase: 'failed', message })
        throw error
      }
      worker = created
      publish({ phase: 'ready', steps: stepsFor(Object.fromEntries(STEP_KINDS.map((kind) => [kind, 'complete']))) })
      scheduleIdleStop()
      return created
    })().finally(() => { starting = undefined })
    return await starting
  }

  const download = async (file, source, signal) => {
    const target = path.join(config.dataRoot, file.local)
    const url = `${source}/${MODEL.repo}/resolve/main/${file.remote}`
    const response = await fetch(url, { signal, redirect: 'follow' })
    if (!response.ok) {
      throw new DownloadError(`HTTP ${response.status}`, { resource: file.local, source,
        reason: response.status === 404 ? 'http' : 'network', status: response.status })
    }
    const total = Number(response.headers.get('content-length') ?? 0) || file.bytes
    const part = `${target}.part`
    const sink = fs.createWriteStream(part)
    let received = 0
    let publishedAt = 0
    try {
      for await (const chunk of response.body) {
        received += chunk.length
        await writeChunk(sink, chunk)
        const now = Date.now()
        if (now - publishedAt >= 250) {
          publishedAt = now
          publish({ phase: 'downloading', resource: file.local, completedBytes: received, totalBytes: total, step: 'model',
            steps: stepsFor({ check: 'complete', model: 'running' }) })
        }
      }
      await new Promise((resolve, reject) => { sink.on('error', reject); sink.end(resolve) })
      await fsp.rename(part, target)
    } catch (error) {
      sink.destroy()
      await fsp.rm(part, { force: true }).catch(() => {})
      throw error
    }
  }

  const prepare = async (signal, source) => {
    await fsp.mkdir(config.dataRoot, { recursive: true })
    publish({ phase: 'checking', step: 'check', startedAt: Date.now(), steps: stepsFor({ check: 'running' }) })
    const origin = source ?? config.sources[0]
    for (const file of MODEL.files) {
      const target = path.join(config.dataRoot, file.local)
      let existing = 0
      try { existing = (await fsp.stat(target)).size } catch {}
      if (existing === file.bytes) continue
      await fsp.rm(target, { force: true }).catch(() => {})
      try {
        await download(file, origin, signal)
      } catch (error) {
        if (signal.aborted) throw error
        const failure = error instanceof DownloadError ? error.download
          : { resource: file.local, source: origin, reason: downloadReason(error) }
        throw new DownloadError(error instanceof Error ? error.message : String(error), failure)
      }
    }
    publish({ phase: 'loading', step: 'verify', startedAt: Date.now(), steps: stepsFor({ check: 'complete', model: 'complete', verify: 'running' }) })
    for (const file of MODEL.files) {
      const target = path.join(config.dataRoot, file.local)
      const size = (await fsp.stat(target)).size
      if (size !== file.bytes) throw new Error(`Файл модели ${file.local} имеет размер ${size} байт вместо ${file.bytes}`)
      if (file.sha256 !== undefined) {
        const digest = await sha256File(target)
        if (digest !== file.sha256) {
          await fsp.rm(target, { force: true }).catch(() => {})
          throw new Error(`Файл модели ${file.local} не прошёл проверку целостности`)
        }
      }
    }
    publish({ phase: 'loading', step: 'load', startedAt: Date.now(), steps: stepsFor({ check: 'complete', model: 'complete', verify: 'complete', load: 'running' }) })
    await startWorker()
  }

  const preparation = {
    snapshot: () => state,
    subscribe(listener) { listeners.add(listener); return () => { listeners.delete(listener) } },
    prepare(options) {
      if (preparing !== undefined) return
      if (state.phase === 'ready' || state.phase === 'standby' || state.phase === 'waking') return
      const abort = new AbortController()
      const task = { abort, settled: Promise.resolve() }
      preparing = task
      task.settled = prepare(abort.signal, options?.downloadSource).catch((error) => {
        if (abort.signal.aborted) {
          publish({ ...state, phase: 'cancelled', steps: state.steps.map((step) => ({ ...step, status: step.status === 'running' ? 'cancelled' : step.status })) })
          return
        }
        publish({ ...state, phase: 'failed', message: error instanceof Error ? error.message : String(error),
          ...(error instanceof DownloadError ? { download: error.download } : {}) })
      }).finally(() => { preparing = undefined })
    },
    async cancel() {
      const task = preparing
      if (task === undefined) return
      publish({ ...state, phase: 'cancelling', startedAt: Date.now() })
      task.abort.abort(new Error('Preparation cancelled'))
      await task.settled
    },
  }

  /** Inspect the managed files without loading the model. */
  const inspect = async () => {
    publish({ ...state, phase: 'checking', step: 'check', startedAt: Date.now(), steps: stepsFor({ check: 'running' }) })
    let complete = true
    for (const file of MODEL.files) {
      try {
        const stat = await fsp.stat(path.join(config.dataRoot, file.local))
        if (stat.size !== file.bytes) complete = false
      } catch { complete = false }
    }
    publish({ phase: complete ? 'standby' : 'unprepared', steps: stepsFor(complete
      ? { check: 'complete', model: 'complete', verify: 'complete' }
      : {}) })
  }

  let queue = Promise.resolve()
  let recheck
  /** Re-read the managed files while they are incomplete, so a model copied in later becomes usable without help. */
  const scheduleRecheck = () => {
    clearInterval(recheck)
    recheck = setInterval(() => {
      if (preparing !== undefined) return
      if (state.phase !== 'unprepared' && state.phase !== 'failed') { clearInterval(recheck); recheck = undefined; return }
      void inspect().catch(() => {})
    }, 5_000)
    recheck.unref?.()
  }

  const transcribe = async (input, signal) => {
    if (state.phase !== 'ready' && state.phase !== 'standby' && state.phase !== 'waking') {
      throw new Error('Модель распознавания не подготовлена: откройте «Плагины» → «Голосовой ввод» и нажмите «Подготовить» в карточке GigaAM v3')
    }
    const run = async () => {
      signal.throwIfAborted()
      const active = await startWorker()
      signal.throwIfAborted()
      const audio = Buffer.from(input.audio).toString('base64')
      const response = await active.request({ audio, language: input.language ?? 'ru' }, signal)
      scheduleIdleStop()
      return { text: String(response.text ?? ''), audioSeconds: Number(response.audioSeconds ?? 0), inferenceSeconds: Number(response.inferenceSeconds ?? 0) }
    }
    const job = queue.then(run, run)
    queue = job.then(() => undefined, () => undefined)
    return await job
  }

  const provider = {
    info: {
      id: PROVIDER_ID,
      name: 'GigaAM v3 (русский)',
      location: 'host-local',
      languages: ['ru', 'auto'],
      setupEstimate: { recommendedDiskBytes: 300_000_000, expectedMemoryBytes: 1_200_000_000, minimumMinutes: 1, maximumMinutes: 5 },
      downloadSources: config.sources,
    },
    preparation,
    transcribe,
  }

  ctx.effect(() => {
    const unregister = ctx.speechToText.register(provider)
    void inspect().catch((error) => { ctx.logger?.warn?.('Voice RU model inspection failed', error) }).finally(scheduleRecheck)
    return async () => {
      clearInterval(recheck)
      listeners.clear()
      clearTimeout(idleTimer)
      await preparing?.settled
      await queue
      stopWorker()
      await unregister()
    }
  })
}
