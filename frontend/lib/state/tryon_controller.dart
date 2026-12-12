import 'dart:async';
import 'dart:io';

import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';

import '../core/app_config.dart';
import '../core/camera_access.dart';
import '../models/garment.dart';
import '../services/backend_client.dart';
import '../services/frame_encoder.dart';

class TryOnController extends ChangeNotifier {
  final BackendClient backend = BackendClient();

  CameraAccessResult? access;
  List<Garment> garments = [];
  String? topId;
  String? bottomId;
  Uint8List? latestFrame;
  double fps = 0;
  bool backendOnline = false;
  bool poseModelReady = true;
  bool wireframe = false;
  String? error;

  bool mirrorOutput = Platform.isWindows;

  TryOnSocket? _socket;
  StreamSubscription<Uint8List>? _socketSub;
  Timer? _responseTimer;
  bool _inFlight = false;
  final _clock = Stopwatch()..start();
  int _lastSentMs = -1000;
  int _fpsWindowStart = 0;
  int _fpsCount = 0;
  bool _disposed = false;
  int _generation = 0;
  Future<void> _cameraWork = Future.value();

  CameraController? get camera => access?.controller;

  bool _active(int generation) => !_disposed && generation == _generation;

  Future<void> start() => openCamera();

  Future<void> refreshGarments() async {
    try {
      final updated = await backend.fetchGarments();
      if (!_disposed) garments = updated;
    } catch (e) {
      if (!_disposed) error = e.toString();
    }
    if (!_disposed) notifyListeners();
  }

  Future<void> openCamera() {
    final generation = ++_generation;
    _cameraWork = _cameraWork.then((_) async {
      await _stopStreaming();
      if (!_active(generation)) return;
      error = null;
      notifyListeners();

      final status = await backend.status();
      if (!_active(generation)) return;
      backendOnline = status != null;
      poseModelReady = status?['pose_model'] == true;
      if (backendOnline) {
        unawaited(refreshGarments());
      } else {
        error =
            'Backend is offline. Start it from the backend folder with python run.py.';
      }
      final opened = await CameraAccessService.open();
      if (!_active(generation)) {
        await opened.controller?.dispose();
        return;
      }
      access = opened;
      notifyListeners();
      if (opened.isGranted && backendOnline) {
        await _startStreaming(generation);
      }
    });
    return _cameraWork;
  }

  void stop() {
    ++_generation;
    _cameraWork = _cameraWork.then((_) => _stopStreaming());
  }

  Future<void> _startStreaming(int generation) async {
    final socket = backend.openTryOnSocket();
    _socket = socket;
    try {
      await socket.ready.timeout(AppConfig.responseTimeout);
      if (!_active(generation)) return;
      _sendOptions();
      _socketSub = socket.frames.listen(
        _onProcessedFrame,
        onError: (Object _) =>
            _connectionFailed(socket, 'Lost connection to the backend.'),
        onDone: () =>
            _connectionFailed(socket, 'The backend closed the camera stream.'),
      );
      await camera!.startImageStream(_onCameraImage);
    } catch (e) {
      if (_active(generation)) {
        _connectionFailed(socket, 'Could not start streaming: $e');
      }
    }
  }

  Future<void> _stopStreaming() async {
    final oldCamera = camera;
    final oldSocket = _socket;
    final oldSubscription = _socketSub;
    _socket = null;
    _socketSub = null;
    _responseTimer?.cancel();
    _inFlight = false;
    latestFrame = null;
    access = null;
    fps = 0;
    _fpsCount = 0;
    _fpsWindowStart = _clock.elapsedMilliseconds;
    await oldSubscription?.cancel();
    if (oldSocket != null) unawaited(_closeSocket(oldSocket));
    try {
      if (oldCamera?.value.isStreamingImages ?? false) {
        await oldCamera!.stopImageStream();
      }
    } catch (_) {
      // The device may have disconnected while streaming.
    }
    try {
      await oldCamera?.dispose();
    } catch (_) {
      // The platform may have already released a disconnected device.
    }
  }

  Future<void> _closeSocket(TryOnSocket socket) async {
    try {
      await socket.close();
    } catch (_) {
      // The transport may already be closed.
    }
  }

  void _connectionFailed(TryOnSocket socket, String message) {
    if (!identical(_socket, socket) || _disposed) return;
    _socket = null;
    _responseTimer?.cancel();
    _inFlight = false;
    latestFrame = null;
    fps = 0;
    error = message;
    unawaited(_closeSocket(socket));
    notifyListeners();
  }

  Future<void> _onCameraImage(CameraImage image) async {
    final socket = _socket;
    final now = _clock.elapsedMilliseconds;
    if (socket == null || _inFlight || _disposed) return;
    if (now - _lastSentMs < 1000 ~/ AppConfig.targetFps) return;
    _inFlight = true;
    _lastSentMs = now;
    try {
      final jpeg = await FrameEncoder.encode(
        image,
        targetWidth: AppConfig.sendWidth,
        quality: AppConfig.jpegQuality,
      );
      if (!identical(_socket, socket) || _disposed) return;
      socket.sendFrame(jpeg);
      _responseTimer = Timer(AppConfig.responseTimeout, () {
        _connectionFailed(
            socket, 'The backend stopped returning camera frames.');
      });
    } catch (e) {
      _connectionFailed(socket, 'Could not send a camera frame: $e');
    }
  }

  void _onProcessedFrame(Uint8List jpeg) {
    if (_disposed || _socket == null) return;
    _responseTimer?.cancel();
    latestFrame = jpeg;
    _inFlight = false;
    _fpsCount++;
    final now = _clock.elapsedMilliseconds;
    final elapsed = now - _fpsWindowStart;
    if (elapsed >= 1000) {
      fps = _fpsCount * 1000 / elapsed;
      _fpsCount = 0;
      _fpsWindowStart = now;
    }
    notifyListeners();
  }

  void _sendOptions() {
    _socket?.setOptions(topId: topId, bottomId: bottomId, wireframe: wireframe);
  }

  void selectGarment(Garment? garment, String category) {
    if (category == 'top') {
      topId = garment?.id;
    } else {
      bottomId = garment?.id;
    }
    _sendOptions();
    notifyListeners();
  }

  void toggleWireframe() {
    wireframe = !wireframe;
    _sendOptions();
    notifyListeners();
  }

  void toggleMirror() {
    mirrorOutput = !mirrorOutput;
    notifyListeners();
  }

  Future<void> deleteGarment(Garment g) async {
    try {
      await backend.deleteGarment(g.id);
      if (_disposed) return;
      if (topId == g.id) topId = null;
      if (bottomId == g.id) bottomId = null;
      _sendOptions();
      await refreshGarments();
    } catch (e) {
      if (_disposed) return;
      error = e.toString();
      notifyListeners();
    }
  }

  @override
  void dispose() {
    _disposed = true;
    stop();
    super.dispose();
  }
}
