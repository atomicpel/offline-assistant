import 'dart:async';

import '../app_log.dart';
import '../native_api.dart';
import 'tts_engine.dart';

/// Speaks text pieces in order as they arrive, with either the built-in Piper
/// voice or the Android system synthesizer.
class SpeechOutput {
  SpeechOutput(this._native, this._piper) {
    _native.events.listen((e) {
      if (e['type'] == 'ttsDone') {
        _systemPending.remove(e['id'] as String);
        _checkSystemDone();
      }
    });
  }

  final NativeApi _native;
  final PiperTts _piper;

  bool useSystemVoice = false;
  double rate = 1.0;

  int _generation = 0;
  final List<String> _queue = [];
  bool _pumping = false;
  bool _finished = false;
  bool _playerStarted = false;
  Completer<void>? _done;

  // system TTS bookkeeping
  final Set<String> _systemPending = {};
  int _utterance = 0;

  bool get isActive => _done != null && !_done!.isCompleted;

  /// Starts a new utterance; stops whatever was playing.
  Future<void> begin() async {
    await stop();
    _generation++;
    _queue.clear();
    _finished = false;
    _playerStarted = false;
    _done = Completer<void>();
  }

  void add(String text) {
    if (text.trim().isEmpty || _done == null || _done!.isCompleted) return;
    _queue.add(text);
    _pump();
  }

  /// No more text will come; returns when everything has been spoken.
  Future<void> finish() {
    final done = _done;
    if (done == null) return Future.value();
    _finished = true;
    _pump();
    return done.future;
  }

  /// Speaks [text] completely and waits until it has been played.
  Future<void> say(String text) async {
    await begin();
    add(text);
    await finish();
  }

  Future<void> stop() async {
    _generation++;
    _queue.clear();
    final done = _done;
    _done = null;
    _systemPending.clear();
    try {
      await _native.playerStop();
      if (useSystemVoice) await _native.ttsStop();
    } catch (_) {}
    if (done != null && !done.isCompleted) done.complete();
  }

  void _complete(int gen) {
    if (gen != _generation) return;
    final done = _done;
    if (done != null && !done.isCompleted) done.complete();
  }

  void _checkSystemDone() {
    if (useSystemVoice && _finished && _queue.isEmpty && _systemPending.isEmpty && !_pumping) {
      _complete(_generation);
    }
  }

  Future<void> _pump() async {
    if (_pumping) return;
    _pumping = true;
    final gen = _generation;
    try {
      while (gen == _generation && _queue.isNotEmpty) {
        final text = _queue.removeAt(0);
        if (useSystemVoice) {
          final id = 'u${++_utterance}';
          _systemPending.add(id);
          final ok = await _native.ttsSpeak(text, id, rate);
          if (!ok) _systemPending.remove(id);
        } else {
          final SynthAudio audio;
          try {
            audio = await _piper.synth(text, speed: rate);
          } catch (e) {
            logMsg('Синтез речи: $e');
            continue;
          }
          if (gen != _generation) break;
          if (!_playerStarted) {
            await _native.playerBegin(audio.sampleRate);
            _playerStarted = true;
          }
          await _native.playerWrite(audio.pcm16);
        }
      }
      if (gen == _generation && _finished && _queue.isEmpty) {
        if (useSystemVoice) {
          // completion comes from ttsDone events
        } else {
          if (_playerStarted) await _native.playerFinish();
          _complete(gen);
        }
      }
    } catch (e) {
      logMsg('Ошибка вывода звука: $e');
      _complete(gen);
    } finally {
      _pumping = false;
    }
    if (gen == _generation) {
      if (_queue.isNotEmpty) {
        _pump();
      } else {
        _checkSystemDone();
      }
    }
  }
}
