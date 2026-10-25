/// Central place for connection and streaming settings.
class AppConfig {
  static const String backendHost = '127.0.0.1';
  static const int backendPort = 8000;

  static String get httpBase => 'http://$backendHost:$backendPort';
  static String get wsUrl => 'ws://$backendHost:$backendPort/ws/tryon';

  /// Frames per second sent to the backend (the backend replies to each one).
  static const int targetFps = 15;

  /// Width (pixels) frames are resized to before JPEG encoding.
  static const int sendWidth = 640;

  static const int jpegQuality = 75;

  /// If the backend does not answer within this time, the next frame is sent anyway.
  static const Duration responseTimeout = Duration(seconds: 2);
}
