import 'package:flutter/material.dart';

import '../assistant.dart';
import '../settings.dart';
import '../changelog.dart';
import 'log_page.dart';
import 'whats_new.dart';

class SettingsPage extends StatefulWidget {
  const SettingsPage({super.key, required this.assistant});

  final Assistant assistant;

  @override
  State<SettingsPage> createState() => _SettingsPageState();
}

class _SettingsPageState extends State<SettingsPage> {
  Assistant get a => widget.assistant;
  AppSettings get s => a.settings;

  bool? _isDefaultAssistant;
  bool _needsReload = false;

  @override
  void initState() {
    super.initState();
    _checkDefault();
  }

  Future<void> _checkDefault() async {
    final v = await a.native.isDefaultAssistant();
    if (mounted) setState(() => _isDefaultAssistant = v);
  }

  Future<void> _changed({bool reload = false}) async {
    if (reload) _needsReload = true;
    setState(() {});
    await a.settingsChanged();
  }

  String _size(int bytes) {
    if (bytes <= 0) return '';
    return '${(bytes / 1024 / 1024 / 1024).toStringAsFixed(2)} ГБ';
  }

  Future<void> _editPrompt() async {
    final controller = TextEditingController(text: s.systemPrompt);
    final result = await showDialog<String>(
      context: context,
      builder: (context) => AlertDialog(
        title: const Text('Инструкция для нейросети'),
        content: SizedBox(
          width: double.maxFinite,
          child: TextField(controller: controller, maxLines: 12, minLines: 6),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(context, defaultSystemPrompt),
            child: const Text('По умолчанию'),
          ),
          TextButton(onPressed: () => Navigator.pop(context), child: const Text('Отмена')),
          FilledButton(onPressed: () => Navigator.pop(context, controller.text), child: const Text('Сохранить')),
        ],
      ),
    );
    controller.dispose();
    if (result != null && result.trim().isNotEmpty) {
      s.systemPrompt = result.trim();
      await _changed();
    }
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return AnimatedBuilder(
      animation: a,
      builder: (context, _) => Scaffold(
        appBar: AppBar(title: const Text('Настройки')),
        body: SafeArea(top: false, child: ListView(
          padding: const EdgeInsets.only(bottom: 32),
          children: [
            const _Header('Нейросеть'),
            ListTile(
              leading: const Icon(Icons.memory),
              title: Text(s.modelName ?? 'Файл не выбран'),
              subtitle: Text([
                if (s.modelSize > 0) _size(s.modelSize),
                if (a.llmLoading) 'загружается…' else if (a.llmReady) 'загружена' else if (a.llmError != null) 'ошибка',
              ].join(' · ')),
              trailing: FilledButton.tonal(onPressed: a.llmLoading ? null : a.pickModel, child: const Text('Выбрать')),
            ),
            if (a.llmError != null)
              Padding(
                padding: const EdgeInsets.symmetric(horizontal: 16),
                child: Text(a.llmError!, style: TextStyle(color: theme.colorScheme.error)),
              ),
            if (a.llm.info.isNotEmpty)
              Padding(
                padding: const EdgeInsets.fromLTRB(16, 0, 16, 8),
                child: Text(a.llm.info, style: theme.textTheme.bodySmall),
              ),
            if (s.modelUri != null) _copyTile(theme),
            _DropdownTile<int>(
              title: 'Размер контекста',
              subtitle: 'Сколько диалога помнит модель. Больше — больше памяти.',
              value: s.contextSize,
              items: const {2048: '2048', 4096: '4096', 8192: '8192'},
              onChanged: (v) {
                s.contextSize = v;
                _changed(reload: true);
              },
            ),
            _SliderTile(
              title: 'Потоки процессора',
              subtitle: 'Авто — по числу быстрых ядер. Все ядра обычно медленнее: '
                  'нейросеть ждёт ядро, занятое озвучкой или экраном.',
              valueLabel: s.threads == 0 ? 'авто (${a.threadCount})' : '${s.threads}',
              value: s.threads.toDouble(),
              min: 0,
              max: a.cpu.total.toDouble(),
              divisions: a.cpu.total,
              onChanged: (v) {
                s.threads = v.round();
                a.llm.setThreads(a.threadCount);
                _changed();
              },
            ),
            _speedTest(theme),
            const _Header('Ускоритель'),
            _draftSection(theme),
            if (_needsReload && s.modelUri != null)
              Padding(
                padding: const EdgeInsets.symmetric(horizontal: 16),
                child: FilledButton.icon(
                  onPressed: a.llmLoading
                      ? null
                      : () {
                          setState(() => _needsReload = false);
                          a.loadModel();
                        },
                  icon: const Icon(Icons.refresh),
                  label: const Text('Перезагрузить модель с новыми настройками'),
                ),
              ),
            _SliderTile(
              title: 'Температура',
              subtitle: 'Ниже — точнее и однообразнее, выше — свободнее',
              valueLabel: s.temperature.toStringAsFixed(1),
              value: s.temperature,
              min: 0,
              max: 1.2,
              divisions: 12,
              onChanged: (v) {
                s.temperature = double.parse(v.toStringAsFixed(1));
                _changed();
              },
            ),
            _DropdownTile<int>(
              title: 'Максимальная длина ответа',
              value: s.maxTokens,
              items: const {150: 'коротко', 400: 'обычно', 800: 'длинно', 1500: 'очень длинно'},
              onChanged: (v) {
                s.maxTokens = v;
                _changed();
              },
            ),
            _DropdownTile<int>(
              title: 'Помнить реплик',
              subtitle: 'Сколько последних вопросов и ответов учитывать',
              value: s.historyTurns,
              items: const {0: 'не помнить', 2: '2', 4: '4', 8: '8'},
              onChanged: (v) {
                s.historyTurns = v;
                _changed();
              },
            ),
            ListTile(
              leading: const Icon(Icons.description_outlined),
              title: const Text('Инструкция для нейросети'),
              subtitle: Text(s.systemPrompt, maxLines: 2, overflow: TextOverflow.ellipsis),
              onTap: _editPrompt,
            ),

            const _Header('Голос'),
            RadioGroupTiles(
              value: s.voice,
              options: const {
                'piper': ('Встроенный голос (Piper)', 'Работает сразу, без установки'),
                'system': ('Системный синтезатор', 'Например RHVoice, если он установлен'),
              },
              onChanged: (v) {
                s.voice = v;
                _changed();
              },
            ),
            _SliderTile(
              title: 'Скорость речи',
              valueLabel: '×${s.speechRate.toStringAsFixed(2)}',
              value: s.speechRate,
              min: 0.7,
              max: 1.6,
              divisions: 18,
              onChanged: (v) {
                s.speechRate = double.parse(v.toStringAsFixed(2));
                _changed();
              },
            ),
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 16),
              child: Align(
                alignment: Alignment.centerLeft,
                child: OutlinedButton.icon(
                  onPressed: a.testVoice,
                  icon: const Icon(Icons.volume_up_outlined),
                  label: const Text('Проверить голос'),
                ),
              ),
            ),

            const _Header('Распознавание'),
            _SliderTile(
              title: 'Пауза в конце фразы',
              subtitle: 'Сколько тишины считать концом вопроса',
              valueLabel: '${s.endSilence.toStringAsFixed(1)} с',
              value: s.endSilence,
              min: 0.5,
              max: 2.0,
              divisions: 15,
              onChanged: (v) {
                s.endSilence = double.parse(v.toStringAsFixed(1));
                _changed();
              },
            ),
            SwitchListTile(
              title: const Text('Микрофон Bluetooth-гарнитуры'),
              subtitle: const Text('Если гарнитура подключена, слушать через неё'),
              value: s.preferBluetooth,
              onChanged: (v) {
                s.preferBluetooth = v;
                _changed();
              },
            ),
            SwitchListTile(
              title: const Text('Звуковой сигнал'),
              subtitle: const Text('Короткий сигнал, когда можно говорить'),
              value: s.beep,
              onChanged: (v) {
                s.beep = v;
                _changed();
              },
            ),
            SwitchListTile(
              title: const Text('Продолжать разговор'),
              subtitle: const Text('После ответа снова слушать, без нажатия кнопки'),
              value: s.followUp,
              onChanged: (v) {
                s.followUp = v;
                _changed();
              },
            ),
            SwitchListTile(
              title: const Text('Озвучивать ответы на текстовые вопросы'),
              value: s.speakTypedAnswers,
              onChanged: (v) {
                s.speakTypedAnswers = v;
                _changed();
              },
            ),

            const _Header('Кнопка гарнитуры и вызов'),
            ListTile(
              leading: Icon(
                _isDefaultAssistant == true ? Icons.check_circle : Icons.info_outline,
                color: _isDefaultAssistant == true ? Colors.green : null,
              ),
              title: Text(_isDefaultAssistant == true
                  ? 'Приложение — помощник по умолчанию'
                  : 'Сделайте приложение помощником по умолчанию'),
              subtitle: const Text(
                'Настройки → Приложения → Приложения по умолчанию → Цифровой помощник → «Ассистент». '
                'Если при нажатии кнопки гарнитуры появится выбор приложения — выберите «Ассистент» и «Всегда». '
                'Если открывается Алиса — в настройках приложения Яндекс сбросьте «Открывать по умолчанию».',
              ),
            ),
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 16),
              child: Align(
                alignment: Alignment.centerLeft,
                child: FilledButton.tonalIcon(
                  onPressed: () async {
                    await a.native.openAssistantSettings();
                  },
                  icon: const Icon(Icons.open_in_new),
                  label: const Text('Открыть настройки помощника'),
                ),
              ),
            ),

            const _Header('О приложении'),
            ListTile(
              leading: const Icon(Icons.new_releases_outlined),
              title: Text('Версия ${a.versionName.isEmpty ? '?' : a.versionName}'),
              subtitle: const Text('Что нового'),
              onTap: () => showWhatsNew(context, changelog, a.versionName),
            ),
            ListTile(
              leading: const Icon(Icons.phone_android),
              title: Text('${a.device['device'] ?? ''}'),
              subtitle: Text(
                'Android API ${a.device['sdk'] ?? '?'}, ядер ${a.device['cpus'] ?? '?'}, '
                'ОЗУ ${a.device['totalRamMb'] ?? '?'} МБ',
              ),
            ),
            ListTile(
              leading: const Icon(Icons.receipt_long_outlined),
              title: const Text('Журнал'),
              subtitle: const Text('Что происходило — пригодится, если что-то не работает'),
              onTap: () => Navigator.of(context).push(MaterialPageRoute<void>(builder: (_) => const LogPage())),
            ),
          ],
        )),
      ),
    );
  }
}

extension on _SettingsPageState {
  Widget _copyTile(ThemeData theme) {
    if (a.copyProgress != null) {
      return Padding(
        padding: const EdgeInsets.fromLTRB(16, 4, 16, 8),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            const Text('Копирую модель в память приложения…'),
            const SizedBox(height: 6),
            LinearProgressIndicator(value: a.copyProgress! > 0 ? a.copyProgress : null),
            TextButton(onPressed: a.cancelCopy, child: const Text('Отмена')),
          ],
        ),
      );
    }
    if (a.modelCopied) {
      return ListTile(
        leading: const Icon(Icons.bolt),
        title: const Text('Модель в памяти приложения'),
        subtitle: const Text('Загружается быстро. Файл в «Загрузках» больше не нужен для работы.'),
        trailing: TextButton(
          onPressed: a.llmLoading ? null : () async {
            await a.deleteModelCopy();
            await a.loadModel();
          },
          child: const Text('Удалить копию'),
        ),
      );
    }
    final freeGb = ((a.device['freeStorageMb'] as int?) ?? 0) / 1024;
    return ListTile(
      leading: const Icon(Icons.drive_file_move_outline),
      title: const Text('Перенести модель в память приложения'),
      subtitle: Text('Загрузка станет в несколько раз быстрее (чтение из «Загрузок» идёт через медленный '
          'слой Android). Займёт ещё ${_size(s.modelSize)}, свободно ${freeGb.toStringAsFixed(1)} ГБ; '
          'файл в «Загрузках» после этого можно удалить.'),
      trailing: FilledButton.tonal(
        onPressed: a.llmLoading ? null : a.copyModelToApp,
        child: const Text('Перенести'),
      ),
      isThreeLine: true,
    );
  }

  Widget _draftSection(ThemeData theme) {
    final muted = theme.textTheme.bodySmall?.copyWith(color: theme.colorScheme.onSurfaceVariant);
    return Padding(
      padding: const EdgeInsets.fromLTRB(16, 0, 16, 8),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            'Спекулятивное декодирование: маленькая модель-помощник угадывает следующие слова, '
            'основная проверяет их одной пачкой. Ответ тот же, но быстрее. Нужен файл помощника '
            'для Gemma 4 E2B: gemma-4-E2B-it-assistant (GGUF, ~170 МБ, например из '
            'huggingface.co/srmiles/gemma-4-E2B-it-assistant-GGUF). Работает только с Gemma 4 E2B. '
            'При первом включении файл сжимается до ~100 МБ (несколько секунд) — без этого он '
            'медленнее, чем вовсе без помощника. В тесте на ARM ускорение около 1,1–1,3 раза; '
            'смотрите «угадано N%» под ответом: чем выше, тем больше выигрыш.',
            style: muted,
          ),
          const SizedBox(height: 8),
          if (a.draftAvailable)
            SwitchListTile(
              contentPadding: EdgeInsets.zero,
              title: Text(a.settings.draftName ?? 'Помощник'),
              subtitle: Text(a.draftLoading
                  ? 'загружается (в первый раз — сжимается)…'
                  : a.llm.draftLoaded
                      ? 'включён'
                      : (a.settings.useDraft ? 'не загружен' : 'выключен')),
              value: a.settings.useDraft,
              onChanged: a.draftLoading || a.llmLoading ? null : (v) => a.setUseDraft(v),
            ),
          if (a.draftError != null)
            Text(a.draftError!, style: TextStyle(color: theme.colorScheme.error)),
          Wrap(
            spacing: 8,
            crossAxisAlignment: WrapCrossAlignment.center,
            children: [
              FilledButton.tonal(
                onPressed: a.draftLoading || a.llmLoading ? null : a.pickDraft,
                child: Text(a.draftAvailable ? 'Другой файл' : 'Выбрать помощника'),
              ),
              if (a.draftAvailable)
                TextButton(
                  onPressed: a.draftLoading ? null : a.removeDraft,
                  child: const Text('Удалить'),
                ),
            ],
          ),
          if (a.draftAvailable)
            _DropdownTile<int>(
              title: 'Угадывать слов за шаг',
              subtitle: 'Рекомендуется 2. Больше — выгодно, только если угадано больше 50%',
              value: a.settings.draftTokens,
              items: const {2: '2', 3: '3', 4: '4'},
              onChanged: (v) => a.setDraftTokens(v),
            ),
        ],
      ),
    );
  }

  Widget _speedTest(ThemeData theme) {
    final results = a.speedResults;
    final best = results.isEmpty
        ? null
        : results.reduce((x, y) => x.exchangeSeconds <= y.exchangeSeconds ? x : y).threads;
    return Padding(
      padding: const EdgeInsets.fromLTRB(16, 0, 16, 8),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              if (a.speedTesting)
                OutlinedButton.icon(
                  onPressed: a.cancelSpeedTest,
                  icon: const Icon(Icons.stop_circle_outlined),
                  label: const Text('Остановить тест'),
                )
              else
                FilledButton.tonalIcon(
                  onPressed: a.llmReady && !a.busy ? a.runSpeedTest : null,
                  icon: const Icon(Icons.speed),
                  label: const Text('Тест скорости'),
                ),
              const SizedBox(width: 12),
              if (a.speedTesting)
                const SizedBox(width: 18, height: 18, child: CircularProgressIndicator(strokeWidth: 2)),
            ],
          ),
          Text(
            'Замерит скорость с разным числом потоков (около минуты) и выберет лучшее.',
            style: theme.textTheme.bodySmall?.copyWith(color: theme.colorScheme.onSurfaceVariant),
          ),
          for (final r in results)
            Padding(
              padding: const EdgeInsets.only(top: 4),
              child: Text(
                '${r.threads} пот.: чтение ${r.prompt.toStringAsFixed(0)} ток/с, '
                'ответ ${r.gen.toStringAsFixed(1)} ток/с${!a.speedTesting && r.threads == best ? '  ← выбрано' : ''}',
                style: theme.textTheme.bodyMedium?.copyWith(
                  fontWeight: !a.speedTesting && r.threads == best ? FontWeight.bold : null,
                ),
              ),
            ),
        ],
      ),
    );
  }
}

class _Header extends StatelessWidget {
  const _Header(this.text);

  final String text;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Padding(
      padding: const EdgeInsets.fromLTRB(16, 24, 16, 4),
      child: Text(text, style: theme.textTheme.titleSmall?.copyWith(color: theme.colorScheme.primary)),
    );
  }
}

class _SliderTile extends StatelessWidget {
  const _SliderTile({
    required this.title,
    this.subtitle,
    required this.valueLabel,
    required this.value,
    required this.min,
    required this.max,
    required this.divisions,
    required this.onChanged,
  });

  final String title;
  final String? subtitle;
  final String valueLabel;
  final double value;
  final double min;
  final double max;
  final int divisions;
  final ValueChanged<double> onChanged;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Padding(
      padding: const EdgeInsets.fromLTRB(16, 8, 16, 0),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Expanded(child: Text(title, style: theme.textTheme.bodyLarge)),
              Text(valueLabel, style: theme.textTheme.bodyMedium),
            ],
          ),
          if (subtitle != null)
            Text(subtitle!, style: theme.textTheme.bodySmall?.copyWith(color: theme.colorScheme.onSurfaceVariant)),
          Slider(
            value: value.clamp(min, max).toDouble(),
            min: min,
            max: max,
            divisions: divisions,
            onChanged: onChanged,
          ),
        ],
      ),
    );
  }
}

class _DropdownTile<T> extends StatelessWidget {
  const _DropdownTile({
    required this.title,
    this.subtitle,
    required this.value,
    required this.items,
    required this.onChanged,
  });

  final String title;
  final String? subtitle;
  final T value;
  final Map<T, String> items;
  final ValueChanged<T> onChanged;

  @override
  Widget build(BuildContext context) {
    final entries = Map<T, String>.of(items);
    entries.putIfAbsent(value, () => '$value');
    return ListTile(
      title: Text(title),
      subtitle: subtitle == null ? null : Text(subtitle!),
      trailing: DropdownButton<T>(
        value: value,
        underline: const SizedBox.shrink(),
        items: [
          for (final e in entries.entries) DropdownMenuItem<T>(value: e.key, child: Text(e.value)),
        ],
        onChanged: (v) {
          if (v != null) onChanged(v);
        },
      ),
    );
  }
}

/// A list of single-choice options with a title and a description each.
class RadioGroupTiles extends StatelessWidget {
  const RadioGroupTiles({super.key, required this.value, required this.options, required this.onChanged});

  final String value;
  final Map<String, (String, String)> options;
  final ValueChanged<String> onChanged;

  @override
  Widget build(BuildContext context) {
    return Column(
      children: [
        for (final e in options.entries)
          ListTile(
            leading: Icon(e.key == value ? Icons.radio_button_checked : Icons.radio_button_unchecked,
                color: e.key == value ? Theme.of(context).colorScheme.primary : null),
            title: Text(e.value.$1),
            subtitle: Text(e.value.$2),
            onTap: () => onChanged(e.key),
          ),
      ],
    );
  }
}
