import 'package:flutter/material.dart';

import 'src/assistant.dart';
import 'src/ui/home_page.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  final assistant = Assistant();
  runApp(AssistantApp(assistant: assistant));
  assistant.init();
}

class AssistantApp extends StatelessWidget {
  const AssistantApp({super.key, required this.assistant});

  final Assistant assistant;

  @override
  Widget build(BuildContext context) {
    const seed = Color(0xFF2E7D6B);
    return MaterialApp(
      title: 'Ассистент',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: seed),
        useMaterial3: true,
      ),
      darkTheme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: seed, brightness: Brightness.dark),
        useMaterial3: true,
      ),
      home: HomePage(assistant: assistant),
    );
  }
}
