import 'package:flutter_test/flutter_test.dart';
import 'package:offline_assistant/src/settings.dart';
import 'package:offline_assistant/src/speech/text_tools.dart';

void main() {
  group('ThinkFilter', () {
    test('removes think blocks split across chunks', () {
      final f = ThinkFilter();
      final out = StringBuffer()
        ..write(f.add('<thi'))
        ..write(f.add('nk>рассуждаю</th'))
        ..write(f.add('ink>Ответ: '))
        ..write(f.add('четыре.'))
        ..write(f.flush());
      expect(out.toString(), 'Ответ: четыре.');
    });

    test('keeps text without tags and partial lookalikes', () {
      final f = ThinkFilter();
      final out = StringBuffer()
        ..write(f.add('a < b и '))
        ..write(f.add('<th'))
        ..write(f.add('e end'))
        ..write(f.flush());
      expect(out.toString(), 'a < b и <the end');
    });
  });

  group('SpeechChunker', () {
    test('splits sentences as they arrive', () {
      final c = SpeechChunker();
      final pieces = <String>[];
      for (final t in ['Привет', '! Сегодня ', 'хорошая погода. Число 3.5 ', 'не режется', '. Конец']) {
        pieces.addAll(c.add(t));
      }
      pieces.addAll(c.flush());
      expect(pieces, ['Привет!', 'Сегодня хорошая погода.', 'Число 3.5 не режется.', 'Конец']);
    });

    test('cuts very long sentences at a clause boundary', () {
      final c = SpeechChunker();
      final long = '${'слово ' * 12}, ${'ещё ' * 30}';
      final pieces = [...c.add(long), ...c.flush()];
      expect(pieces.length, greaterThan(1));
      expect(pieces.join(' ').replaceAll(RegExp(r'\s+'), ' '), long.trim().replaceAll(RegExp(r'\s+'), ' '));
    });
  });

  test('cleanForSpeech strips markup, emoji and links', () {
    expect(cleanForSpeech('**Жирный** текст 😀 https://example.com/x'), 'Жирный текст ссылка');
    expect(cleanForSpeech('- пункт один\n- пункт два'), 'пункт один пункт два');
  });

  test('cleanForDisplay removes bold and headings', () {
    expect(cleanForDisplay('## Итог\n**Да**, это так.'), 'Итог\nДа, это так.');
  });

  test('Russian time and date', () {
    expect(timeInWords(DateTime(2026, 10, 20, 14, 5)), 'Сейчас четырнадцать часов пять минут.');
    expect(timeInWords(DateTime(2026, 10, 20, 21, 1)), 'Сейчас двадцать один час одна минута.');
    expect(timeInWords(DateTime(2026, 10, 20, 2, 22)), 'Сейчас два часа двадцать две минуты.');
    expect(timeInWords(DateTime(2026, 10, 20, 0, 0)), 'Сейчас ровно ноль часов.');
    expect(dateInWords(DateTime(2026, 10, 20)), 'Сегодня вторник, двадцатое октября.');
    expect(plural(11, 'час', 'часа', 'часов'), 'часов');
    expect(plural(23, 'час', 'часа', 'часов'), 'часа');
  });

  test('default system prompt is Russian and short-answer oriented', () {
    expect(defaultSystemPrompt, contains('по-русски'));
  });
}
