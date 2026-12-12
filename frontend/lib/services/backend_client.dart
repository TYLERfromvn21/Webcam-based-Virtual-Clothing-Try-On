import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:http/http.dart' as http;
import 'package:web_socket_channel/io.dart';
import 'package:web_socket_channel/web_socket_channel.dart';

import '../core/app_config.dart';
import '../models/garment.dart';

class BackendException implements Exception {
  BackendException(this.message);
  final String message;
  @override
  String toString() => message;
}

/// REST + WebSocket client for the Python backend.
class BackendClient {
  Uri _uri(String path) => Uri.parse('${AppConfig.httpBase}$path');

  Future<bool> health() async {
    try {
      final r =
          await http.get(_uri('/health')).timeout(const Duration(seconds: 2));
      return r.statusCode == 200;
    } catch (_) {
      return false;
    }
  }

  /// Returns the status payload ({pose_model: bool, ...}) or null if offline.
  Future<Map<String, dynamic>?> status() async {
    try {
      final r =
          await http.get(_uri('/health')).timeout(const Duration(seconds: 2));
      return r.statusCode == 200
          ? jsonDecode(r.body) as Map<String, dynamic>
          : null;
    } catch (_) {
      return null;
    }
  }

  Future<List<Garment>> fetchGarments() async {
    final r = await http.get(_uri('/garments'));
    if (r.statusCode != 200) {
      throw BackendException('Failed to load garments (${r.statusCode})');
    }
    final list =
        (jsonDecode(r.body)['garments'] as List).cast<Map<String, dynamic>>();
    return list.map(Garment.fromJson).toList();
  }

  /// Uploads a photo; the backend extracts the garment and adds it to the wardrobe.
  Future<Garment> extractGarment({
    required Uint8List bytes,
    required String filename,
    required String category,
    String name = '',
    String source = 'person',
  }) async {
    final req = http.MultipartRequest('POST', _uri('/garments/extract'))
      ..fields['category'] = category
      ..fields['name'] = name
      ..fields['source'] = source
      ..files
          .add(http.MultipartFile.fromBytes('file', bytes, filename: filename));
    final streamed = await req.send().timeout(const Duration(seconds: 90));
    final body = await streamed.stream.bytesToString();
    if (streamed.statusCode != 200) {
      String detail = body;
      try {
        detail = jsonDecode(body)['detail'] as String;
      } catch (_) {}
      throw BackendException(detail);
    }
    return Garment.fromJson(jsonDecode(body) as Map<String, dynamic>);
  }

  Future<void> deleteGarment(String id) async {
    final response = await http.delete(_uri('/garments/$id'));
    if (response.statusCode != 200) {
      throw BackendException(
          'Could not delete the garment (${response.statusCode}).');
    }
  }

  TryOnSocket openTryOnSocket() =>
      TryOnSocket(IOWebSocketChannel.connect(AppConfig.wsUrl));
}

/// Sends JPEG frames, receives processed JPEG frames.
class TryOnSocket {
  TryOnSocket(this._channel);
  final WebSocketChannel _channel;

  Stream<Uint8List> get frames => _channel.stream
      .where((m) => m is List<int>)
      .map((m) => m is Uint8List ? m : Uint8List.fromList(m as List<int>));

  Future<void> get ready => _channel.ready;

  void sendFrame(Uint8List jpeg) => _channel.sink.add(jpeg);

  void setOptions({String? topId, String? bottomId, required bool wireframe}) {
    _channel.sink.add(jsonEncode({
      'top_id': topId,
      'bottom_id': bottomId,
      'wireframe': wireframe,
    }));
  }

  Future<void> close() => _channel.sink.close();
}
