/// Text helpers for streaming model output into speech.
library;

/// Removes `<think>...</think>` blocks from streamed text (some models reason
/// aloud before answering). Tags may be split across chunks.
class ThinkFilter {
  static const _open = '<think>';
  static const _close = '</think>';

  bool _inside = false;
  String _carry = '';

  /// Returns the visible part of [chunk].
  String add(String chunk) {
    var s = _carry + chunk;
    _carry = '';
    final out = StringBuffer();
    while (s.isNotEmpty) {
      final tag = _inside ? _close : _open;
      final i = s.indexOf(tag);
      if (i >= 0) {
        if (!_inside) out.write(s.substring(0, i));
        s = s.substring(i + tag.length);
        _inside = !_inside;
        continue;
      }
      // keep a possible partial tag at the end for the next chunk
      var keep = 0;
      for (var k = tag.length - 1; k > 0; k--) {
        if (s.length >= k && tag.startsWith(s.substring(s.length - k))) {
          keep = k;
          break;
        }
      }
      if (!_inside) out.write(s.substring(0, s.length - keep));
      _carry = s.substring(s.length - keep);
      s = '';
    }
    return out.toString();
  }

  /// Text held back at the end of the stream (an incomplete tag that never closed).
  String flush() {
    final rest = _inside ? '' : _carry;
    _carry = '';
    _inside = false;
    return rest;
  }
}

/// Splits streamed text into pieces that can be spoken one by one:
/// whole sentences, or clause-sized parts of very long sentences.
class SpeechChunker {
  final StringBuffer _buf = StringBuffer();
  bool _first = true;

  static final _sentenceEnd = RegExp(r'[.!?…]+["»)\]]*(?=\s)|\n+');
  static final _clauseEnd = RegExp(r'[,;:—–](?=\s)');

  List<String> add(String text) {
    _buf.write(text);
    final result = <String>[];
    while (true) {
      final piece = _take();
      if (piece == null) break;
      if (piece.trim().isNotEmpty) result.add(piece.trim());
    }
    return result;
  }

  List<String> flush() {
    final rest = _buf.toString().trim();
    _buf.clear();
    _first = true;
    return rest.isEmpty ? const [] : [rest];
  }

  String? _take() {
    final s = _buf.toString();
    final minLen = _first ? 4 : 20;

    for (final m in _sentenceEnd.allMatches(s)) {
      if (m.end >= minLen) return _cut(s, m.end);
    }
    // Long sentence without an end yet: cut at a clause boundary.
    final clauseLimit = _first ? 60 : 140;
    if (s.length > clauseLimit) {
      int? at;
      for (final m in _clauseEnd.allMatches(s)) {
        if (m.end >= 30) at = m.end;
      }
      if (at != null) return _cut(s, at);
    }
    if (s.length > 260) {
      final space = s.lastIndexOf(' ', 240);
      if (space > 40) return _cut(s, space);
    }
    return null;
  }

  String _cut(String s, int at) {
    _buf
      ..clear()
      ..write(s.substring(at));
    _first = false;
    return s.substring(0, at);
  }
}

final _url = RegExp(r'https?://\S+');
final _markup = RegExp(r'[*_`#>|~]+');
final _bullet = RegExp(r'^\s*[-•]\s+', multiLine: true);
final _emoji = RegExp(
  r'[\u{1F000}-\u{1FAFF}\u{2600}-\u{27BF}\u{2B00}-\u{2BFF}\u{FE0F}\u{200D}\u{20E3}]',
  unicode: true,
);
final _spaces = RegExp(r'\s+');

/// Prepares a piece of model output for the speech synthesizer.
String cleanForSpeech(String text) {
  var s = text.replaceAll(_url, ' ссылка ');
  s = s.replaceAll(_bullet, '');
  s = s.replaceAll(_markup, ' ');
  s = s.replaceAll(_emoji, '');
  s = s.replaceAll('°C', ' градусов');
  s = s.replaceAll('%', ' процентов');
  s = s.replaceAll(_spaces, ' ').trim();
  return s;
}

final _bold = RegExp(r'\*\*|__');
final _heading = RegExp(r'^#{1,6}\s+', multiLine: true);

/// Removes the most common Markdown from the text shown on screen.
String cleanForDisplay(String text) => text.replaceAll(_bold, '').replaceAll(_heading, '');

// ---------------------------------------------------------------------------
// Russian numbers for time and date answers
// ---------------------------------------------------------------------------

const _units = ['ноль', 'один', 'два', 'три', 'четыре', 'пять', 'шесть', 'семь', 'восемь', 'девять'];
const _unitsFem = ['ноль', 'одна', 'две', 'три', 'четыре', 'пять', 'шесть', 'семь', 'восемь', 'девять'];
const _teens = [
  'десять', 'одиннадцать', 'двенадцать', 'тринадцать', 'четырнадцать',
  'пятнадцать', 'шестнадцать', 'семнадцать', 'восемнадцать', 'девятнадцать',
];
const _tens = ['', '', 'двадцать', 'тридцать', 'сорок', 'пятьдесят'];

/// 0..59 in words.
String numberWords(int n, {bool feminine = false}) {
  final units = feminine ? _unitsFem : _units;
  if (n < 10) return units[n];
  if (n < 20) return _teens[n - 10];
  final t = _tens[n ~/ 10];
  final u = n % 10;
  return u == 0 ? t : '$t ${units[u]}';
}

/// Picks the Russian plural form: 1 час, 2 часа, 5 часов.
String plural(int n, String one, String few, String many) {
  final n10 = n % 10;
  final n100 = n % 100;
  if (n10 == 1 && n100 != 11) return one;
  if (n10 >= 2 && n10 <= 4 && (n100 < 12 || n100 > 14)) return few;
  return many;
}

String timeInWords(DateTime t) {
  final h = t.hour;
  final m = t.minute;
  final hours = '${numberWords(h)} ${plural(h, 'час', 'часа', 'часов')}';
  if (m == 0) return 'Сейчас ровно $hours.';
  final minutes = '${numberWords(m, feminine: true)} ${plural(m, 'минута', 'минуты', 'минут')}';
  return 'Сейчас $hours $minutes.';
}

const _ordinalDays = [
  '', 'первое', 'второе', 'третье', 'четвёртое', 'пятое', 'шестое', 'седьмое', 'восьмое',
  'девятое', 'десятое', 'одиннадцатое', 'двенадцатое', 'тринадцатое', 'четырнадцатое',
  'пятнадцатое', 'шестнадцатое', 'семнадцатое', 'восемнадцатое', 'девятнадцатое', 'двадцатое',
  'двадцать первое', 'двадцать второе', 'двадцать третье', 'двадцать четвёртое',
  'двадцать пятое', 'двадцать шестое', 'двадцать седьмое', 'двадцать восьмое',
  'двадцать девятое', 'тридцатое', 'тридцать первое',
];
const monthsGenitive = [
  '', 'января', 'февраля', 'марта', 'апреля', 'мая', 'июня', 'июля', 'августа',
  'сентября', 'октября', 'ноября', 'декабря',
];
const weekdays = ['', 'понедельник', 'вторник', 'среда', 'четверг', 'пятница', 'суббота', 'воскресенье'];

String dateInWords(DateTime d) =>
    'Сегодня ${weekdays[d.weekday]}, ${_ordinalDays[d.day]} ${monthsGenitive[d.month]}.';

/// Date line for the system prompt (digits are fine for the model).
String dateForPrompt(DateTime d) =>
    '${weekdays[d.weekday]}, ${d.day} ${monthsGenitive[d.month]} ${d.year} года';
