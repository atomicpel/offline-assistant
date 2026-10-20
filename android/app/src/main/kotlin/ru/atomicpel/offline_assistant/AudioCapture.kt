package ru.atomicpel.offline_assistant

import android.annotation.SuppressLint
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.media.AudioDeviceInfo
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Build
import android.os.SystemClock
import android.util.Log
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

/**
 * Records 16 kHz mono PCM16 from the microphone. If asked, it first routes
 * capture to a Bluetooth headset (SCO) so the headset microphone is used.
 * All methods are blocking and must be called from a background thread.
 */
class AudioCapture(
    private val context: Context,
    private val onData: (ByteArray) -> Unit,
    private val onError: (String) -> Unit,
) {
    companion object {
        const val SAMPLE_RATE = 16000
        private const val TAG = "AudioCapture"
    }

    private val audioManager = context.getSystemService(Context.AUDIO_SERVICE) as AudioManager

    @Volatile
    private var running = false
    private var thread: Thread? = null
    private var record: AudioRecord? = null
    private var bluetoothActive = false
    private var previousMode = AudioManager.MODE_NORMAL

    /** Starts recording. Returns true if the Bluetooth headset microphone is used. */
    @SuppressLint("MissingPermission")
    @Synchronized
    fun start(preferBluetooth: Boolean): Boolean {
        stopLocked()

        bluetoothActive = preferBluetooth && routeToBluetooth()
        val source = if (bluetoothActive) {
            MediaRecorder.AudioSource.VOICE_COMMUNICATION
        } else {
            MediaRecorder.AudioSource.VOICE_RECOGNITION
        }

        val minBuffer = AudioRecord.getMinBufferSize(
            SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT
        )
        val bufferSize = maxOf(minBuffer, SAMPLE_RATE) // >= 0.5 s

        var rec: AudioRecord? = null
        try {
            rec = AudioRecord(
                source, SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT, bufferSize
            )
            if (rec.state != AudioRecord.STATE_INITIALIZED) {
                throw IllegalStateException("микрофон недоступен")
            }
            rec.startRecording()
            if (rec.recordingState != AudioRecord.RECORDSTATE_RECORDING) {
                throw IllegalStateException("микрофон занят другим приложением")
            }
        } catch (e: Exception) {
            rec?.release()
            releaseBluetooth()
            throw e
        }

        record = rec
        running = true
        val activeRecord = rec
        thread = Thread({
            val chunk = ByteArray(3200) // 100 ms
            while (running) {
                val n = activeRecord.read(chunk, 0, chunk.size)
                if (n > 0) {
                    onData(chunk.copyOf(n))
                } else if (n < 0) {
                    if (running) onError("Ошибка чтения микрофона ($n)")
                    break
                }
            }
        }, "audio-capture").also { it.start() }

        return bluetoothActive
    }

    @Synchronized
    fun stop() {
        stopLocked()
    }

    private fun stopLocked() {
        running = false
        record?.let {
            try {
                it.stop()
            } catch (_: Exception) {
            }
        }
        thread?.join(1000)
        thread = null
        record?.release()
        record = null
        if (bluetoothActive) {
            releaseBluetooth()
            bluetoothActive = false
        }
    }

    private fun routeToBluetooth(): Boolean {
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                val device = audioManager.availableCommunicationDevices.firstOrNull {
                    it.type == AudioDeviceInfo.TYPE_BLUETOOTH_SCO ||
                        it.type == AudioDeviceInfo.TYPE_BLE_HEADSET
                } ?: return false
                previousMode = audioManager.mode
                audioManager.mode = AudioManager.MODE_IN_COMMUNICATION
                if (!audioManager.setCommunicationDevice(device)) {
                    audioManager.mode = previousMode
                    return false
                }
                val deadline = SystemClock.elapsedRealtime() + 2500
                while (SystemClock.elapsedRealtime() < deadline) {
                    if (audioManager.communicationDevice?.id == device.id) break
                    Thread.sleep(50)
                }
                Thread.sleep(300) // let the SCO link settle, otherwise the first words are lost
                return true
            }

            @Suppress("DEPRECATION")
            if (!audioManager.isBluetoothScoAvailableOffCall) return false
            val hasHeadset = audioManager.getDevices(AudioManager.GET_DEVICES_INPUTS).any {
                it.type == AudioDeviceInfo.TYPE_BLUETOOTH_SCO
            }
            if (!hasHeadset) return false

            previousMode = audioManager.mode
            audioManager.mode = AudioManager.MODE_IN_COMMUNICATION
            val connected = CountDownLatch(1)
            val receiver = object : BroadcastReceiver() {
                override fun onReceive(c: Context?, intent: Intent?) {
                    val state = intent?.getIntExtra(AudioManager.EXTRA_SCO_AUDIO_STATE, -1)
                    if (state == AudioManager.SCO_AUDIO_STATE_CONNECTED) connected.countDown()
                }
            }
            val filter = IntentFilter(AudioManager.ACTION_SCO_AUDIO_STATE_UPDATED)
            if (Build.VERSION.SDK_INT >= 33) {
                context.registerReceiver(receiver, filter, Context.RECEIVER_EXPORTED)
            } else {
                context.registerReceiver(receiver, filter)
            }
            try {
                @Suppress("DEPRECATION")
                audioManager.startBluetoothSco()
                @Suppress("DEPRECATION")
                audioManager.isBluetoothScoOn = true
                if (!connected.await(3, TimeUnit.SECONDS)) {
                    releaseBluetooth()
                    return false
                }
            } finally {
                context.unregisterReceiver(receiver)
            }
            Thread.sleep(200)
            return true
        } catch (e: Exception) {
            Log.w(TAG, "Bluetooth routing failed", e)
            releaseBluetooth()
            return false
        }
    }

    private fun releaseBluetooth() {
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                audioManager.clearCommunicationDevice()
            } else {
                @Suppress("DEPRECATION")
                audioManager.isBluetoothScoOn = false
                @Suppress("DEPRECATION")
                audioManager.stopBluetoothSco()
            }
            audioManager.mode = previousMode
        } catch (e: Exception) {
            Log.w(TAG, "Bluetooth release failed", e)
        }
    }

    /** True if a Bluetooth headset that can carry voice is connected. */
    fun bluetoothHeadsetAvailable(): Boolean {
        return try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                audioManager.availableCommunicationDevices.any {
                    it.type == AudioDeviceInfo.TYPE_BLUETOOTH_SCO ||
                        it.type == AudioDeviceInfo.TYPE_BLE_HEADSET
                }
            } else {
                audioManager.getDevices(AudioManager.GET_DEVICES_INPUTS).any {
                    it.type == AudioDeviceInfo.TYPE_BLUETOOTH_SCO
                }
            }
        } catch (_: Exception) {
            false
        }
    }
}
