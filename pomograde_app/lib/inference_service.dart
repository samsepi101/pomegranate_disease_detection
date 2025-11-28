// lib/inference_service.dart
import 'dart:io';
import 'dart:typed_data';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart' show rootBundle;
import 'package:tflite_flutter/tflite_flutter.dart';
import 'package:image/image.dart' as img;

/// Inference service for FLOAT32 TFLite models only.
/// - Model input must be float32 (not uint8).
/// - Default float normalization is 0..1. If your model expects -1..1, set
///   floatInputRangeMinusOneToOne = true.
class InferenceService {
  /// Set this to the correct asset path for your float32 model.
  static const String modelAsset = 'assets/best_float32.tflite';

  /// Local temporary model file path (written once)
  static String? _modelFilePath;

  /// If true, float models will be fed values in [-1, 1] rather than [0, 1].
  static const bool floatInputRangeMinusOneToOne = false;

  /// Prepare model: copy asset bytes to a temp file. Call once in main isolate.
  static Future<void> prepareModel() async {
    if (_modelFilePath != null) return; // already prepared

    final byteData = await rootBundle.load(modelAsset);
    final bytes = byteData.buffer.asUint8List();

    final tmp = Directory.systemTemp;

    // Keep temp filename same as asset filename for clarity
    final modelFile = File('${tmp.path}/${modelAsset.split('/').last}');

    if (!await modelFile.exists()) {
      await modelFile.writeAsBytes(bytes, flush: true);
    } else {
      final existingLen = await modelFile.length();
      if (existingLen != bytes.length) {
        await modelFile.writeAsBytes(bytes, flush: true);
      }
    }

    _modelFilePath = modelFile.path;
  }

  /// Run inference on [imageFile]. Will call prepareModel() if not prepared.
  /// Returns raw output vector (logits) as List<double>.
  static Future<List<double>> runInference(File imageFile) async {
    if (_modelFilePath == null) {
      await prepareModel();
    }

    final params = {
      'imagePath': imageFile.path,
      'modelPath': _modelFilePath!,
    };

    final result = await compute(_inferenceIsolate, params);
    return List<double>.from(result);
  }
}

/// Background isolate entry (runs in separate isolate)
Future<List<double>> _inferenceIsolate(Map<String, dynamic> params) async {
  final String imagePath = params['imagePath'] as String;
  final String modelPath = params['modelPath'] as String;

  final interpreter = await Interpreter.fromFile(File(modelPath));
  try {
    interpreter.allocateTensors();

    // Read model input/output shapes
    final List<int> inputShape = interpreter.getInputTensor(0).shape; // [1,H,W,C]
    if (inputShape.length != 4) {
      interpreter.close();
      throw Exception('Model input tensor not 4D: $inputShape');
    }
    final int height = inputShape[1];
    final int width = inputShape[2];
    final int channels = inputShape[3];

    final List<int> outputShape = interpreter.getOutputTensor(0).shape; // [1,numClasses]
    if (outputShape.length < 2) {
      interpreter.close();
      throw Exception('Model output tensor unexpected: $outputShape');
    }
    final int numClasses = outputShape[1];

    // Load and decode image
    final raw = await File(imagePath).readAsBytes();
    img.Image? image = img.decodeImage(raw);
    if (image == null) {
      interpreter.close();
      throw Exception('Failed to decode image: $imagePath');
    }

    // Normalize EXIF rotation so camera images match gallery orientation
    image = img.bakeOrientation(image);

    // Debug: original size
    print('DEBUG: original image size: ${image.width}x${image.height}   path: $imagePath');

    // Resize to model input size
    final img.Image resized = img.copyResize(image, width: width, height: height);

    // Get raw bytes from resized image
    final Uint8List rawBytes = resized.getBytes();

    // Ensure RGBA layout (4 bytes/pixel). Expand from RGB if necessary.
    final int expectedLen = width * height * 4;
    Uint8List rgba;
    if (rawBytes.length == expectedLen) {
      rgba = rawBytes;
    } else if (rawBytes.length == width * height * 3) {
      rgba = Uint8List(expectedLen);
      final int px = width * height;
      for (int i = 0; i < px; i++) {
        final int ri = i * 3;
        final int wi = i * 4;
        rgba[wi] = rawBytes[ri];
        rgba[wi + 1] = rawBytes[ri + 1];
        rgba[wi + 2] = rawBytes[ri + 2];
        rgba[wi + 3] = 255;
      }
      print('DEBUG: expanded RGB->RGBA for $imagePath (3->4 bytes/pixel).');
    } else {
      interpreter.close();
      throw Exception(
        'Unexpected image byte length for $imagePath: got ${rawBytes.length} '
        'but expected $expectedLen (resized ${resized.width}x${resized.height}).'
      );
    }

    print('DEBUG: resized image size: ${resized.width}x${resized.height}, rgba.length=${rgba.length}');

    // Build nested List structure expected by interpreter: [1][H][W][C]
    // For float32 models: normalize pixels to 0..1 (or -1..1 if configured)
    final List input = List.generate(
      1,
      (_) => List.generate(
        height,
        (y) => List.generate(
          width,
          (x) {
            final int base = (y * width + x) * 4;
            final int rInt = rgba[base];
            final int gInt = rgba[base + 1];
            final int bInt = rgba[base + 2];

            double r = rInt / 255.0;
            double g = gInt / 255.0;
            double b = bInt / 255.0;
            if (InferenceService.floatInputRangeMinusOneToOne) {
              r = (r * 2.0) - 1.0;
              g = (g * 2.0) - 1.0;
              b = (b * 2.0) - 1.0;
            }

            if (channels == 3) {
              return [r, g, b];
            } else if (channels == 1) {
              final double gray = 0.2989 * r + 0.5870 * g + 0.1140 * b;
              return [gray];
            } else {
              final List<double> arr = [r, g, b];
              while (arr.length < channels) arr.add(0.0);
              return arr;
            }
          },
        ),
      ),
    );

    // Prepare float output buffer shaped [1, numClasses]
    final output = List.generate(1, (_) => List.filled(numClasses, 0.0));

    // Run inference
    interpreter.run(input, output);

    // Extract logits as List<double>
    final List<double> logits = List<double>.from(output[0]);

    interpreter.close();
    return logits;
  } catch (e) {
    try {
      interpreter.close();
    } catch (_) {}
    rethrow;
  }
}
