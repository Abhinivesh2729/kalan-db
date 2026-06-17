import 'dart:convert';

import 'package:http/http.dart' as http;
import 'package:vectordb_flutter/vectordb.dart';

/// One retrieval → generation round-trip result.
class RagAnswer {
  RagAnswer({
    required this.answer,
    required this.sources,
    required this.embedMs,
    required this.retrieveMs,
    required this.generateMs,
  });

  final String answer;
  final List<SearchResult> sources;
  final double embedMs;
  final double retrieveMs;
  final double generateMs;

  double get totalMs => embedMs + retrieveMs + generateMs;
}

/// Thrown when generation cannot proceed (e.g. no API key / network error).
class RagException implements Exception {
  RagException(this.message);
  final String message;
  @override
  String toString() => 'RagException: $message';
}

/// On-device RAG: embed + retrieve locally, then ground a Gemini 2.5 Flash Lite
/// answer on the retrieved chunks. Retrieval is fully offline; only generation
/// calls the network.
class RagAgent {
  RagAgent({
    required this.edb,
    required String apiKey,
    this.model = 'gemini-2.5-flash-lite',
    this.topK = 5,
    // ignore: prefer_initializing_formals — kept private deliberately.
  }) : _apiKey = apiKey;

  final EmbeddedVectorDB edb;
  final String _apiKey;
  final String model;
  final int topK;

  bool get hasKey => _apiKey.isNotEmpty;

  /// Retrieves the most relevant chunks for [question] without calling Gemini.
  Future<List<SearchResult>> retrieve(
    String question, {
    MetadataFilter? filter,
  }) {
    return edb.search(
      question,
      topK: topK,
      mode: SearchMode.hybrid,
      filter: filter,
    );
  }

  /// Full pipeline: embed → hybrid retrieve → grounded generation.
  Future<RagAnswer> ask(String question, {MetadataFilter? filter}) async {
    final sw = Stopwatch()..start();
    final vec = await edb.embedder.embed(question, isQuery: true);
    final embedMs = sw.elapsedMicroseconds / 1000.0;

    sw.reset();
    final sources = await edb.db.search(
      vec,
      queryText: question,
      topK: topK,
      mode: SearchMode.hybrid,
      filter: filter,
    );
    final retrieveMs = sw.elapsedMicroseconds / 1000.0;

    if (!hasKey) {
      throw RagException(
        'No GEMINI_API_KEY set. Pass --dart-define=GEMINI_API_KEY=… to '
        'enable answer generation. Retrieval still works.',
      );
    }

    sw.reset();
    final answer = await _generate(question, sources);
    final generateMs = sw.elapsedMicroseconds / 1000.0;

    return RagAnswer(
      answer: answer,
      sources: sources,
      embedMs: embedMs,
      retrieveMs: retrieveMs,
      generateMs: generateMs,
    );
  }

  Future<String> _generate(String question, List<SearchResult> sources) async {
    final context = StringBuffer();
    for (final s in sources) {
      context.writeln(
        '[chunk ${s.chunkId} • ${s.chunk.subject} '
        'grade ${s.chunk.grade} • ch ${s.chunk.chapter} • p ${s.chunk.page}]',
      );
      context.writeln(s.chunk.text.trim());
      context.writeln();
    }

    final prompt =
        '''
You are a study assistant for a Class 10 Mathematics textbook. Answer the
student's question using ONLY the context passages below. If the answer is not
in the context, say you don't have that information in the textbook.

Format your answer as **Markdown**:
- Use short headings and **bold** for key terms.
- Use bullet or numbered lists for steps.
- Render every mathematical expression as LaTeX: inline as \$...\$ and
  display/standalone equations as \$\$...\$\$ (e.g. \$\$x = \\frac{-b \\pm \\sqrt{b^2 - 4ac}}{2a}\$\$).
- Use fenced code blocks only for actual code.

Be concise and cite the chunk ids you used in square brackets, e.g. [chunk 297].

CONTEXT:
$context
QUESTION: $question

ANSWER:''';

    final uri = Uri.parse(
      'https://generativelanguage.googleapis.com/v1beta/models/'
      '$model:generateContent?key=$_apiKey',
    );
    final body = jsonEncode({
      'contents': [
        {
          'parts': [
            {'text': prompt},
          ],
        },
      ],
      'generationConfig': {'temperature': 0.2, 'maxOutputTokens': 1024},
    });

    final resp = await http.post(
      uri,
      headers: {'Content-Type': 'application/json'},
      body: body,
    );
    if (resp.statusCode != 200) {
      throw RagException('Gemini HTTP ${resp.statusCode}: ${resp.body}');
    }
    final json = jsonDecode(resp.body) as Map<String, dynamic>;
    final candidates = json['candidates'] as List?;
    if (candidates == null || candidates.isEmpty) {
      throw RagException('Gemini returned no candidates: ${resp.body}');
    }
    final parts = (candidates.first['content']?['parts'] as List?) ?? const [];
    final text = parts
        .map((p) => (p as Map<String, dynamic>)['text'] as String? ?? '')
        .join();
    return text.trim().isEmpty ? '(empty response)' : text.trim();
  }
}
