import 'dart:async';
import 'dart:typed_data';

import 'app_log.dart';
import 'assistant.dart';
import 'speech/stt_engine.dart';

/// Automatic self-check used by the CI emulator test (scripts/smoke_test.sh).
/// Started only by an explicit intent with a model file from the app's own
/// folder (see MainActivity). Writes "SMOKE: ..." lines to the log.
Future<void> runSmokeTest(Assistant a, Map<String, dynamic> trigger) async {
  logMsg('SMOKE: start');
  try {
    logMsg('SMOKE: stt=${a.sttReady} ${a.sttError ?? ''} tts=${a.ttsReady} ${a.ttsError ?? ''}');

    // 1. Speech synthesis -> speech recognition round trip.
    if (a.sttReady && a.ttsReady) {
      final sw = Stopwatch()..start();
      final audio = await a.piper.synth('Привет! Сколько километров от Керчи до Феодосии?');
      logMsg('SMOKE: tts ${audio.pcm16.length ~/ 2} samples @ ${audio.sampleRate} Hz in ${sw.elapsedMilliseconds} ms');
      final pcm = _resampleTo16k(audio.pcm16, audio.sampleRate);

      final phrases = <String>[];
      final flushed = Completer<void>();
      final sub = a.stt.events.listen((e) {
        if (e is SttPhrase) phrases.add(e.text);
        if (e is SttFlushed && !flushed.isCompleted) flushed.complete();
      });
      sw.reset();
      a.stt.begin(endSilence: 0.8);
      final silence = Uint8List(16000); // 0.5 s
      a.stt.feed(silence);
      for (var i = 0; i < pcm.length; i += 3200) {
        a.stt.feed(Uint8List.sublistView(pcm, i, i + 3200 > pcm.length ? pcm.length : i + 3200));
      }
      a.stt.feed(Uint8List(48000)); // 1.5 s of silence ends the phrase
      a.stt.flush();
      await flushed.future.timeout(const Duration(minutes: 3));
      await sub.cancel();
      logMsg('SMOKE: stt "${phrases.join(' | ')}" in ${sw.elapsedMilliseconds} ms');
    }

    // 2. Language model from the given file.
    final uri = trigger['model'] as String?;
    if (uri != null) {
      a.settings
        ..modelUri = uri
        ..modelName = uri.split('/').last
        ..modelSize = -1;
      await a.loadModel();
      logMsg('SMOKE: llm loaded=${a.llmReady} ${a.llmError ?? ''}');
      logMsg('SMOKE: llm info ${a.llm.info.replaceAll('\n', ' / ')}');
      await a.warmUp();
      logMsg('SMOKE: warm-up done');
      if (a.llmReady) {
        await a.runSpeedTest().timeout(const Duration(minutes: 5));
        logMsg('SMOKE: speed ${a.speedResults.map((r) => '${r.threads}:${r.prompt.toStringAsFixed(0)}/${r.gen.toStringAsFixed(1)}').join(' ')} '
            '-> threads ${a.threadCount}');
      }

      // 3. Full answer, spoken.
      if (a.llmReady) {
        final question = (trigger['question'] as String?) ?? 'Привет!';
        await a.ask(question, spoken: true).timeout(const Duration(minutes: 5));
        final answer = a.entries.isEmpty ? '' : a.entries.last.text;
        logMsg('SMOKE: answer "${answer.replaceAll('\n', ' ')}" (${a.entries.last.meta ?? ''})');
        // Second question checks that the context cache is reused.
        await a.ask('And then?', spoken: false).timeout(const Duration(minutes: 5));
        logMsg('SMOKE: second answer (${a.entries.last.meta ?? ''})');
      }
    }
    logMsg('SMOKE: done');
  } catch (e, st) {
    logMsg('SMOKE: error $e\n$st');
    logMsg('SMOKE: done');
  }
}

/// Linear resampling of mono PCM16 LE to 16 kHz.
Uint8List _resampleTo16k(Uint8List pcm16, int rate) {
  final src = ByteData.sublistView(pcm16);
  final n = pcm16.length ~/ 2;
  if (rate == 16000) return pcm16;
  final outCount = (n * 16000 / rate).floor();
  final out = Uint8List(outCount * 2);
  final dst = ByteData.sublistView(out);
  for (var i = 0; i < outCount; i++) {
    final pos = i * rate / 16000;
    final j = pos.floor();
    final f = pos - j;
    final a = src.getInt16(j * 2, Endian.little);
    final b = j + 1 < n ? src.getInt16((j + 1) * 2, Endian.little) : a;
    dst.setInt16(i * 2, (a + (b - a) * f).round(), Endian.little);
  }
  return out;
}
