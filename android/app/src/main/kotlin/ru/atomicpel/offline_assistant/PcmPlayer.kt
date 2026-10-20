package ru.atomicpel.offline_assistant

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.os.SystemClock
import android.util.Log
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.LinkedBlockingQueue

/**
 * Streams PCM16 mono audio (speech synthesized on the Dart side) to the
 * speaker / headphones. Chunks are queued and written by one worker thread;
 * finish() reports when everything queued so far has actually been played.
 */
class PcmPlayer {
    companion object {
        private const val TAG = "PcmPlayer"
    }

    private sealed class Item {
        class Pcm(val generation: Int, val data: ShortArray) : Item()
        class Drain(val generation: Int, val callback: () -> Unit) : Item()
    }

    private val queue = LinkedBlockingQueue<Item>()
    private val lock = Object()

    @Volatile
    private var generation = 0
    private var track: AudioTrack? = null
    private var sampleRate = 0
    private var framesWritten = 0L
    private val pendingDrains = mutableListOf<() -> Unit>()

    private val worker = Thread({ loop() }, "pcm-player").apply {
        isDaemon = true
        start()
    }

    /** Prepares playback at the given sample rate. */
    fun begin(rate: Int) {
        synchronized(lock) {
            if (track == null || sampleRate != rate) {
                releaseTrackLocked()
                sampleRate = rate
                val minBuffer = AudioTrack.getMinBufferSize(
                    rate, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_16BIT
                )
                track = AudioTrack.Builder()
                    .setAudioAttributes(
                        AudioAttributes.Builder()
                            .setUsage(AudioAttributes.USAGE_MEDIA)
                            .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                            .build()
                    )
                    .setAudioFormat(
                        AudioFormat.Builder()
                            .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                            .setSampleRate(rate)
                            .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                            .build()
                    )
                    .setBufferSizeInBytes(maxOf(minBuffer, rate / 5 * 2)) // >= 200 ms
                    .setTransferMode(AudioTrack.MODE_STREAM)
                    .build()
                framesWritten = 0
            }
        }
    }

    /** Queues little-endian PCM16 bytes. */
    fun write(bytes: ByteArray) {
        val shorts = ShortArray(bytes.size / 2)
        ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer().get(shorts)
        queue.put(Item.Pcm(generation, shorts))
    }

    /** Calls [callback] (on the worker thread) once all queued audio has been played or stopped. */
    fun finish(callback: () -> Unit) {
        queue.put(Item.Drain(generation, callback))
    }

    /** Stops immediately and drops everything queued. */
    fun stop() {
        val drains: List<() -> Unit>
        synchronized(lock) {
            generation++
            queue.clear()
            track?.let {
                try {
                    it.pause()
                    it.flush()
                    it.stop()
                } catch (_: Exception) {
                }
            }
            framesWritten = 0
            drains = pendingDrains.toList()
            pendingDrains.clear()
        }
        drains.forEach { safeCall(it) }
    }

    fun release() {
        stop()
        synchronized(lock) { releaseTrackLocked() }
    }

    private fun releaseTrackLocked() {
        track?.let {
            try {
                it.stop()
            } catch (_: Exception) {
            }
            it.release()
        }
        track = null
        framesWritten = 0
    }

    private fun loop() {
        while (true) {
            val item = try {
                queue.take()
            } catch (_: InterruptedException) {
                return
            }
            try {
                when (item) {
                    is Item.Pcm -> playChunk(item)
                    is Item.Drain -> drain(item)
                }
            } catch (e: Exception) {
                Log.e(TAG, "playback error", e)
                if (item is Item.Drain) safeCall(item.callback)
            }
        }
    }

    private fun playChunk(item: Item.Pcm) {
        val t: AudioTrack
        synchronized(lock) {
            if (item.generation != generation) return
            t = track ?: return
            if (t.playState != AudioTrack.PLAYSTATE_PLAYING) t.play()
        }
        var offset = 0
        while (offset < item.data.size) {
            if (item.generation != generation) return
            // write in slices so stop() takes effect quickly
            val n = minOf(2048, item.data.size - offset)
            val written = t.write(item.data, offset, n)
            if (written <= 0) return
            offset += written
            synchronized(lock) {
                if (item.generation == generation) framesWritten += written
            }
        }
    }

    private fun drain(item: Item.Drain) {
        val t: AudioTrack?
        val target: Long
        val rate: Int
        synchronized(lock) {
            if (item.generation != generation) {
                // stopped meanwhile
                t = null; target = 0; rate = 1
            } else {
                t = track
                target = framesWritten
                rate = maxOf(sampleRate, 1)
                pendingDrains.add(item.callback)
            }
        }
        if (t == null) {
            safeCall(item.callback)
            return
        }

        // Pad with silence so the tail of short utterances is pushed through the buffer.
        val pad = ShortArray(maxOf(t.bufferSizeInFrames, rate / 10))
        if (t.playState != AudioTrack.PLAYSTATE_PLAYING) t.play()
        t.write(pad, 0, pad.size)

        val deadline = SystemClock.elapsedRealtime() +
            ((target - t.playbackHeadPosition.toLong()).coerceAtLeast(0) * 1000 / rate) + 3000
        while (item.generation == generation && SystemClock.elapsedRealtime() < deadline) {
            val head = t.playbackHeadPosition.toLong() and 0xFFFFFFFFL
            if (head >= target) break
            Thread.sleep(20)
        }

        val run: Boolean
        synchronized(lock) {
            run = pendingDrains.remove(item.callback)
            if (item.generation == generation) {
                try {
                    t.pause()
                    t.flush()
                    t.stop()
                } catch (_: Exception) {
                }
                framesWritten = 0
            }
        }
        if (run) safeCall(item.callback)
    }

    private fun safeCall(cb: () -> Unit) {
        try {
            cb()
        } catch (e: Exception) {
            Log.e(TAG, "callback error", e)
        }
    }
}
