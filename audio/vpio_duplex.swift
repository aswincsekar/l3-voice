import AVFoundation
import Foundation

// Native macOS Full-Duplex Hardware AEC Bridge using AVAudioEngine + VoiceProcessingIO
// (the exact same hardware-accelerated echo canceller used by FaceTime & Zoom on MacBook speakers).
//
// Wire Protocol:
//   stdin  -> [uint8 cmd][uint32_le len][payload]
//              cmd=1 (PLAY): 24 kHz float32 mono PCM payload to enqueue on AVAudioPlayerNode
//              cmd=2 (STOP): immediate playback interrupt (barge-in cutoff)
//              cmd=3 (QUIT): clean exit
//   stdout -> [uint8 0x01][uint8 is_playing][uint32_le n_bytes][16 kHz float32 mono hardware-AEC PCM]

final class VPIODuplexBridge {
    private let engine = AVAudioEngine()
    private let player = AVAudioPlayerNode()
    private let playFmt = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 24000.0, channels: 1, interleaved: false)!
    private let micOutFmt = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16000.0, channels: 1, interleaved: false)!

    private let stateLock = NSLock()
    private var scheduledCount: Int = 0
    private var playGeneration: UInt64 = 0
    private var outAccum: [Float] = []
    private let chunkSamples = 640 // 40 ms @ 16 kHz

    private let stdoutFD = FileHandle.standardOutput.fileDescriptor

    private func writeAll(_ ptr: UnsafeRawPointer, count: Int) {
        var offset = 0
        while offset < count {
            let n = Darwin.write(stdoutFD, ptr.advanced(by: offset), count - offset)
            if n <= 0 { break }
            offset += n
        }
    }

    private func emitMicChunk(_ samples: [Float], isPlaying: UInt8) {
        var header = [UInt8](repeating: 0, count: 6)
        header[0] = 0x01
        header[1] = isPlaying
        var nBytes = UInt32(samples.count * MemoryLayout<Float>.size).littleEndian
        withUnsafeBytes(of: &nBytes) { raw in
            for i in 0..<4 { header[2 + i] = raw[i] }
        }
        header.withUnsafeBytes { hPtr in
            writeAll(hPtr.baseAddress!, count: 6)
        }
        samples.withUnsafeBytes { sPtr in
            writeAll(sPtr.baseAddress!, count: samples.count * MemoryLayout<Float>.size)
        }
    }

    func start() throws {
        // Attach & connect playback graph FIRST, then enable Apple VoiceProcessingIO on input+output
        engine.attach(player)
        engine.connect(player, to: engine.mainMixerNode, format: playFmt)
        _ = engine.mainMixerNode

        try engine.inputNode.setVoiceProcessingEnabled(true)
        try engine.outputNode.setVoiceProcessingEnabled(true)
        engine.inputNode.isVoiceProcessingBypassed = false
        engine.inputNode.isVoiceProcessingAGCEnabled = false

        var loggedFmt = false

        let inNode = engine.inputNode
        inNode.installTap(onBus: 0, bufferSize: 1920, format: nil) { [weak self] buffer, _ in
            guard let self = self else { return }
            let srcFmt = buffer.format
            if !loggedFmt {
                loggedFmt = true
                var chInfo = ""
                let nFrames = Int(buffer.frameLength)
                if let chData = buffer.floatChannelData {
                    for c in 0..<Int(srcFmt.channelCount) {
                        var sumSq: Double = 0
                        for i in 0..<nFrames { let v = Double(chData[c][i]); sumSq += v * v }
                        let db = 20.0 * log10(max(sqrt(sumSq / Double(max(nFrames, 1))), 1e-6))
                        chInfo += " ch\(c)=\(String(format: "%.1f", db))"
                    }
                }
                fputs("[VPIO] Active tap: \(Int(srcFmt.sampleRate))Hz ch=\(srcFmt.channelCount) (\(chInfo)) -> 16kHz mono\n", stderr)
                fflush(stderr)
            }
            guard buffer.frameLength > 0, let ch0 = buffer.floatChannelData?[0] else { return }

            // Channel 0 of macOS VoiceProcessingIO is the hardware-echo-cancelled voice signal!
            let nFrames = Int(buffer.frameLength)
            let sr = srcFmt.sampleRate
            var downsampled: [Float] = []
            if abs(sr - 48000.0) < 1.0 {
                let nOut = nFrames / 3
                downsampled.reserveCapacity(nOut)
                for i in 0..<nOut {
                    let j = i * 3
                    downsampled.append((ch0[j] + ch0[j + 1] + ch0[j + 2]) * (1.0 / 3.0))
                }
            } else {
                let step = sr / 16000.0
                let nOut = Int(Double(nFrames) / step)
                downsampled.reserveCapacity(nOut)
                for i in 0..<nOut {
                    let idx = min(nFrames - 1, Int(Double(i) * step))
                    downsampled.append(ch0[idx])
                }
            }

            self.stateLock.lock()
            let playingFlag: UInt8 = self.scheduledCount > 0 ? 1 : 0
            self.outAccum.append(contentsOf: downsampled)
            var toEmit: [[Float]] = []
            while self.outAccum.count >= self.chunkSamples {
                toEmit.append(Array(self.outAccum.prefix(self.chunkSamples)))
                self.outAccum.removeFirst(self.chunkSamples)
            }
            self.stateLock.unlock()

            for blk in toEmit {
                self.emitMicChunk(blk, isPlaying: playingFlag)
            }
        }

        engine.prepare()
        try engine.start()
        player.play()
        fputs("[VPIO] Started Apple VoiceProcessingIO hardware AEC (play=24kHz -> outputNode)\n", stderr)
        fflush(stderr)
    }

    func enqueueAudio(_ data: Data) {
        let count = data.count / MemoryLayout<Float>.size
        guard count > 0 else { return }
        guard let buf = AVAudioPCMBuffer(pcmFormat: playFmt, frameCapacity: AVAudioFrameCount(count)) else { return }
        buf.frameLength = AVAudioFrameCount(count)
        data.withUnsafeBytes { raw in
            if let src = raw.bindMemory(to: Float.self).baseAddress, let dst = buf.floatChannelData?[0] {
                dst.update(from: src, count: count)
            }
        }

        stateLock.lock()
        scheduledCount += 1
        let gen = playGeneration
        stateLock.unlock()

        if !player.isPlaying {
            player.play()
        }
        player.scheduleBuffer(buf, completionCallbackType: .dataPlayedBack) { [weak self] _ in
            guard let self = self else { return }
            self.stateLock.lock()
            if self.playGeneration == gen && self.scheduledCount > 0 {
                self.scheduledCount -= 1
            }
            self.stateLock.unlock()
        }
    }

    func stopPlayback() {
        stateLock.lock()
        playGeneration &+= 1
        scheduledCount = 0
        stateLock.unlock()
        player.stop()
        player.play()
    }

    func shutdown() {
        player.stop()
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
    }
}

func readExact(fd: Int32, count: Int) -> Data? {
    if count == 0 { return Data() }
    var buf = Data(count: count)
    var offset = 0
    let ok = buf.withUnsafeMutableBytes { raw -> Bool in
        guard let base = raw.baseAddress else { return false }
        while offset < count {
            let n = Darwin.read(fd, base.advanced(by: offset), count - offset)
            if n <= 0 { return false }
            offset += n
        }
        return true
    }
    return ok ? buf : nil
}

let bridge = VPIODuplexBridge()
do {
    try bridge.start()
} catch {
    fputs("[VPIO] Failed to start: \(error)\n", stderr)
    exit(1)
}

let stdinFD = FileHandle.standardInput.fileDescriptor
while let hdr = readExact(fd: stdinFD, count: 5) {
    let cmd = hdr[0]
    let len = Int(UInt32(hdr[1]) | (UInt32(hdr[2]) << 8) | (UInt32(hdr[3]) << 16) | (UInt32(hdr[4]) << 24))
    guard let payload = readExact(fd: stdinFD, count: len) else { break }
    if cmd == 1 {
        bridge.enqueueAudio(payload)
    } else if cmd == 2 {
        bridge.stopPlayback()
    } else if cmd == 3 {
        break
    }
}

bridge.shutdown()
