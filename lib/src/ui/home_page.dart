import 'package:flutter/material.dart';

import '../assistant.dart';
import 'settings_page.dart';
import 'whats_new.dart';

class HomePage extends StatefulWidget {
  const HomePage({super.key, required this.assistant});

  final Assistant assistant;

  @override
  State<HomePage> createState() => _HomePageState();
}

class _HomePageState extends State<HomePage> {
  final _scroll = ScrollController();
  final _input = TextEditingController();
  int _lastCount = 0;
  int _lastLength = 0;

  Assistant get a => widget.assistant;

  @override
  void initState() {
    super.initState();
    a.addListener(_autoScroll);
    a.addListener(_maybeShowWhatsNew);
  }

  @override
  void dispose() {
    a.removeListener(_autoScroll);
    a.removeListener(_maybeShowWhatsNew);
    _scroll.dispose();
    _input.dispose();
    super.dispose();
  }

  bool _whatsNewShown = false;

  void _maybeShowWhatsNew() {
    if (_whatsNewShown || a.state == AssistantState.starting || !a.settingsLoaded) return;
    _whatsNewShown = true;
    final entries = a.unseenChangelog();
    a.markChangelogSeen();
    if (entries.isEmpty) return;
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted) showWhatsNew(context, entries, a.versionName);
    });
  }

  void _autoScroll() {
    final count = a.entries.length;
    final length = count == 0 ? 0 : a.entries.last.text.length;
    if (count == _lastCount && length == _lastLength) return;
    _lastCount = count;
    _lastLength = length;
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (_scroll.hasClients) {
        _scroll.animateTo(
          _scroll.position.maxScrollExtent,
          duration: const Duration(milliseconds: 200),
          curve: Curves.easeOut,
        );
      }
    });
  }

  void _send() {
    final text = _input.text.trim();
    if (text.isEmpty) return;
    _input.clear();
    FocusScope.of(context).unfocus();
    a.ask(text, spoken: false);
  }

  void _openSettings() {
    Navigator.of(context).push(MaterialPageRoute<void>(builder: (_) => SettingsPage(assistant: a)));
  }

  @override
  Widget build(BuildContext context) {
    return AnimatedBuilder(
      animation: a,
      builder: (context, _) {
        final scheme = Theme.of(context).colorScheme;
        return Scaffold(
          appBar: AppBar(
            title: const Text('Ассистент'),
            actions: [
              IconButton(
                tooltip: 'Новый разговор',
                icon: const Icon(Icons.add_comment_outlined),
                onPressed: a.entries.isEmpty ? null : a.newConversation,
              ),
              IconButton(
                tooltip: 'Настройки',
                icon: const Icon(Icons.tune),
                onPressed: a.settingsLoaded ? _openSettings : null,
              ),
            ],
          ),
          body: SafeArea(
            child: Column(
              children: [
                _SetupBanner(assistant: a, onOpenSettings: _openSettings),
                Expanded(
                  child: a.entries.isEmpty
                      ? _EmptyHint(assistant: a)
                      : ListView.builder(
                          controller: _scroll,
                          padding: const EdgeInsets.fromLTRB(12, 8, 12, 8),
                          itemCount: a.entries.length,
                          itemBuilder: (context, i) => _Bubble(entry: a.entries[i]),
                        ),
                ),
                _StatusLine(assistant: a),
                Padding(
                  padding: const EdgeInsets.fromLTRB(12, 4, 12, 12),
                  child: Row(
                    children: [
                      Expanded(
                        child: TextField(
                          controller: _input,
                          minLines: 1,
                          maxLines: 4,
                          textInputAction: TextInputAction.send,
                          onSubmitted: (_) => _send(),
                          decoration: InputDecoration(
                            hintText: 'Или напишите вопрос',
                            filled: true,
                            fillColor: scheme.surfaceContainerHighest,
                            border: OutlineInputBorder(
                              borderRadius: BorderRadius.circular(24),
                              borderSide: BorderSide.none,
                            ),
                            contentPadding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
                            suffixIcon: IconButton(
                              icon: const Icon(Icons.send),
                              onPressed: _send,
                            ),
                          ),
                        ),
                      ),
                      const SizedBox(width: 12),
                      _MicButton(assistant: a),
                    ],
                  ),
                ),
              ],
            ),
          ),
        );
      },
    );
  }
}

class _MicButton extends StatelessWidget {
  const _MicButton({required this.assistant});

  final Assistant assistant;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final state = assistant.state;
    final listening = state == AssistantState.listening;
    final busy = state == AssistantState.thinking ||
        state == AssistantState.speaking ||
        state == AssistantState.recognizing;

    final Color bg;
    final Color fg;
    final IconData icon;
    if (listening) {
      bg = scheme.error;
      fg = scheme.onError;
      icon = Icons.mic;
    } else if (busy) {
      bg = scheme.secondary;
      fg = scheme.onSecondary;
      icon = Icons.stop_rounded;
    } else {
      bg = scheme.primary;
      fg = scheme.onPrimary;
      icon = Icons.mic_none_rounded;
    }
    final size = listening && assistant.heardSpeech ? 68.0 : 60.0;

    return Semantics(
      button: true,
      label: listening ? 'Закончить фразу' : (busy ? 'Остановить' : 'Говорить'),
      child: AnimatedContainer(
        duration: const Duration(milliseconds: 180),
        width: size,
        height: size,
        decoration: BoxDecoration(
          color: bg,
          shape: BoxShape.circle,
          boxShadow: [
            if (listening)
              BoxShadow(color: bg.withValues(alpha: 0.45), blurRadius: 18, spreadRadius: 2),
          ],
        ),
        child: Material(
          color: Colors.transparent,
          shape: const CircleBorder(),
          child: InkWell(
            customBorder: const CircleBorder(),
            onTap: state == AssistantState.starting ? null : assistant.micPressed,
            child: Icon(icon, color: fg, size: 30),
          ),
        ),
      ),
    );
  }
}

class _StatusLine extends StatelessWidget {
  const _StatusLine({required this.assistant});

  final Assistant assistant;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final showSpinner = assistant.state == AssistantState.starting ||
        assistant.state == AssistantState.thinking ||
        assistant.state == AssistantState.recognizing ||
        assistant.llmLoading;
    return Padding(
      padding: const EdgeInsets.fromLTRB(16, 4, 16, 4),
      child: Row(
        children: [
          if (showSpinner) ...[
            const SizedBox(width: 14, height: 14, child: CircularProgressIndicator(strokeWidth: 2)),
            const SizedBox(width: 10),
          ],
          Expanded(
            child: Text(
              assistant.status,
              style: theme.textTheme.bodyMedium?.copyWith(color: theme.colorScheme.onSurfaceVariant),
              maxLines: 2,
              overflow: TextOverflow.ellipsis,
            ),
          ),
        ],
      ),
    );
  }
}

class _Bubble extends StatelessWidget {
  const _Bubble({required this.entry});

  final ChatEntry entry;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;

    if (entry.role == 'info') {
      return Padding(
        padding: const EdgeInsets.symmetric(vertical: 8),
        child: Text(
          entry.text,
          textAlign: TextAlign.center,
          style: theme.textTheme.bodySmall?.copyWith(color: scheme.onSurfaceVariant),
        ),
      );
    }

    final isUser = entry.role == 'user';
    final text = entry.streaming ? '${entry.text}▍' : entry.text;
    return Align(
      alignment: isUser ? Alignment.centerRight : Alignment.centerLeft,
      child: ConstrainedBox(
        constraints: BoxConstraints(maxWidth: MediaQuery.sizeOf(context).width * 0.85),
        child: Column(
          crossAxisAlignment: isUser ? CrossAxisAlignment.end : CrossAxisAlignment.start,
          children: [
            Container(
              margin: const EdgeInsets.symmetric(vertical: 4),
              padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
              decoration: BoxDecoration(
                color: isUser ? scheme.primaryContainer : scheme.surfaceContainerHighest,
                borderRadius: BorderRadius.only(
                  topLeft: const Radius.circular(18),
                  topRight: const Radius.circular(18),
                  bottomLeft: Radius.circular(isUser ? 18 : 4),
                  bottomRight: Radius.circular(isUser ? 4 : 18),
                ),
              ),
              child: SelectableText(
                text.isEmpty ? '…' : text,
                style: theme.textTheme.bodyLarge?.copyWith(
                  color: isUser ? scheme.onPrimaryContainer : scheme.onSurface,
                ),
              ),
            ),
            if (entry.meta != null && !entry.streaming)
              Padding(
                padding: const EdgeInsets.only(left: 6, right: 6, bottom: 4),
                child: Text(
                  entry.meta!,
                  style: theme.textTheme.labelSmall?.copyWith(color: scheme.onSurfaceVariant),
                ),
              ),
          ],
        ),
      ),
    );
  }
}

class _EmptyHint extends StatelessWidget {
  const _EmptyHint({required this.assistant});

  final Assistant assistant;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Center(
      child: Padding(
        padding: const EdgeInsets.all(32),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Icon(Icons.graphic_eq_rounded, size: 56, color: theme.colorScheme.primary),
            const SizedBox(height: 16),
            Text('Спросите что-нибудь', style: theme.textTheme.titleLarge),
            const SizedBox(height: 8),
            Text(
              'Всё работает на телефоне, без интернета: распознавание речи, нейросеть и голос.',
              textAlign: TextAlign.center,
              style: theme.textTheme.bodyMedium?.copyWith(color: theme.colorScheme.onSurfaceVariant),
            ),
          ],
        ),
      ),
    );
  }
}

/// Shows what still has to be done before the assistant can answer.
class _SetupBanner extends StatelessWidget {
  const _SetupBanner({required this.assistant, required this.onOpenSettings});

  final Assistant assistant;
  final VoidCallback onOpenSettings;

  @override
  Widget build(BuildContext context) {
    final a = assistant;
    if (!a.settingsLoaded) {
      if (a.setupError == null) return const SizedBox.shrink();
      return _card(context, [Text(a.setupError!)]);
    }
    final items = <Widget>[];

    if (a.setupError != null) items.add(Text(a.setupError!));
    if (a.assetProgress != null) {
      items.add(const Text('Подготовка моделей речи (один раз после установки)…'));
      items.add(Padding(
        padding: const EdgeInsets.only(top: 6),
        child: LinearProgressIndicator(value: a.assetProgress),
      ));
    }
    if (a.sttError != null) items.add(Text('Распознавание речи: ${a.sttError}'));
    if (a.ttsError != null) items.add(Text('Голос: ${a.ttsError}'));
    if (!a.micGranted && a.state != AssistantState.starting) {
      items.add(_row(context, 'Нужен доступ к микрофону', 'Разрешить', a.requestMicrophone));
    }
    if (a.settings.modelUri == null) {
      items.add(_row(context, 'Выберите файл нейросети (.gguf), например Gemma 4 E2B из «Загрузок»',
          'Выбрать', a.pickModel));
    } else if (a.llmLoading) {
      items.add(Text('Загружаю ${a.settings.modelName ?? 'модель'}…'));
      items.add(Padding(
        padding: const EdgeInsets.only(top: 6),
        child: LinearProgressIndicator(value: a.llmLoadProgress > 0 ? a.llmLoadProgress : null),
      ));
    } else if (a.llmError != null) {
      items.add(Text(a.llmError!));
      items.add(Wrap(spacing: 8, children: [
        TextButton(onPressed: a.loadModel, child: const Text('Повторить')),
        TextButton(onPressed: a.pickModel, child: const Text('Другой файл')),
        TextButton(onPressed: onOpenSettings, child: const Text('Настройки')),
      ]));
    }
    if (a.copyProgress != null) {
      items.add(const Text('Копирую модель в память приложения…'));
      items.add(Padding(
        padding: const EdgeInsets.only(top: 6),
        child: LinearProgressIndicator(value: a.copyProgress! > 0 ? a.copyProgress : null),
      ));
    }
    if (a.memoryWarning != null) items.add(Text(a.memoryWarning!));
    if (items.isEmpty) return const SizedBox.shrink();
    return _card(context, items);
  }

  Widget _card(BuildContext context, List<Widget> children) {
    final scheme = Theme.of(context).colorScheme;
    return Container(
      width: double.infinity,
      margin: const EdgeInsets.fromLTRB(12, 8, 12, 0),
      padding: const EdgeInsets.all(12),
      decoration: BoxDecoration(
        color: scheme.secondaryContainer,
        borderRadius: BorderRadius.circular(16),
      ),
      child: DefaultTextStyle.merge(
        style: TextStyle(color: scheme.onSecondaryContainer),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            for (final c in children) Padding(padding: const EdgeInsets.symmetric(vertical: 2), child: c),
          ],
        ),
      ),
    );
  }

  Widget _row(BuildContext context, String text, String action, VoidCallback onPressed) {
    return Row(
      children: [
        Expanded(child: Text(text)),
        const SizedBox(width: 8),
        FilledButton.tonal(onPressed: onPressed, child: Text(action)),
      ],
    );
  }
}
