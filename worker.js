/** Speech worker: load the pinned GigaAM ONNX model once and answer newline-delimited JSON jobs. */
import { createRequire } from 'node:module'
import path from 'node:path'
import { createInterface } from 'node:readline'

const require = createRequire(import.meta.url)
const config = JSON.parse(process.argv[2] ?? '{}')

/** Load the native bindings from this package first, then from the DSH installation. */
function loadSherpa() {
  const failures = []
  try {
    return require('sherpa-onnx-node')
  } catch (error) {
    failures.push(error instanceof Error ? error.message : String(error))
  }
  const anchors = []
  if (typeof process.env.DSH_INSTALL_DIR === 'string' && process.env.DSH_INSTALL_DIR !== '') anchors.push(process.env.DSH_INSTALL_DIR)
  if (typeof process.execPath === 'string' && process.execPath !== '') {
    const resources = path.dirname(process.execPath)
    anchors.push(path.join(resources, 'resources', 'app.asar', 'dsh'))
    anchors.push(path.join(resources, 'resources', 'app.asar'))
  }
  for (const anchor of anchors) {
    try {
      return require(require.resolve('sherpa-onnx-node', { paths: [anchor] }))
    } catch (error) {
      failures.push(`${anchor}: ${error instanceof Error ? error.message : String(error)}`)
    }
  }
  throw new Error(`sherpa-onnx-node is unavailable:\n${failures.join('\n')}`)
}

function send(message) {
  process.stdout.write(`${JSON.stringify(message)}\n`)
}

/** Decode the canonical 16 kHz mono PCM16 WAV produced by the browser recorder. */
function decodeWave(bytes) {
  if (bytes.length < 44 || bytes.toString('ascii', 0, 4) !== 'RIFF' || bytes.toString('ascii', 8, 12) !== 'WAVE') {
    throw new Error('Audio is not a RIFF/WAVE stream')
  }
  let offset = 12
  let format
  let data
  while (offset + 8 <= bytes.length) {
    const id = bytes.toString('ascii', offset, offset + 4)
    const size = bytes.readUInt32LE(offset + 4)
    const body = bytes.subarray(offset + 8, offset + 8 + size)
    if (id === 'fmt ') format = body
    else if (id === 'data') data = body
    offset += 8 + size + (size % 2)
  }
  if (format === undefined || data === undefined) throw new Error('Audio is missing its format or data chunk')
  const channels = format.readUInt16LE(2)
  const sampleRate = format.readUInt32LE(4)
  const bits = format.readUInt16LE(14)
  if (format.readUInt16LE(0) !== 1 || bits !== 16) throw new Error(`Unsupported audio encoding: ${bits} bit`)
  const frames = Math.floor(data.length / (2 * channels))
  const samples = new Float32Array(frames)
  for (let frame = 0; frame < frames; frame++) {
    let sum = 0
    for (let channel = 0; channel < channels; channel++) sum += data.readInt16LE(frame * 2 * channels + channel * 2) / 32768
    samples[frame] = sum / channels
  }
  if (sampleRate === 16000) return { samples, sampleRate }
  const ratio = 16000 / sampleRate
  const resampled = new Float32Array(Math.floor(frames * ratio))
  for (let index = 0; index < resampled.length; index++) {
    const position = index / ratio
    const left = Math.floor(position)
    const fraction = position - left
    const a = samples[left] ?? 0
    const b = samples[left + 1] ?? a
    resampled[index] = a + (b - a) * fraction
  }
  return { samples: resampled, sampleRate: 16000 }
}

let recognizer
try {
  const sherpa = loadSherpa()
  recognizer = new sherpa.OfflineRecognizer({
    featConfig: { sampleRate: 16000, featureDim: 80 },
    modelConfig: {
      nemoCtc: { model: config.model },
      tokens: config.tokens,
      modelType: 'nemo_ctc',
      numThreads: Number.isFinite(config.threads) ? config.threads : 2,
      provider: 'cpu',
      debug: 0,
    },
  })
} catch (error) {
  send({ fatal: error instanceof Error ? error.message : String(error) })
  process.exit(1)
}

send({ ready: true })

const lines = createInterface({ input: process.stdin, crlfDelay: Infinity })
lines.on('line', (line) => {
  if (line.trim() === '') return
  let job
  try { job = JSON.parse(line) } catch { return }
  try {
    const { samples, sampleRate } = decodeWave(Buffer.from(String(job.audio ?? ''), 'base64'))
    const audioSeconds = samples.length / sampleRate
    const stream = recognizer.createStream()
    stream.acceptWaveform({ samples, sampleRate })
    const began = performance.now()
    recognizer.decode(stream)
    const inferenceSeconds = (performance.now() - began) / 1000
    const text = String(recognizer.getResult(stream).text ?? '').trim()
    send({ id: job.id, text, audioSeconds, inferenceSeconds })
  } catch (error) {
    send({ id: job.id, error: error instanceof Error ? error.message : String(error) })
  }
})
lines.on('close', () => { process.exit(0) })
