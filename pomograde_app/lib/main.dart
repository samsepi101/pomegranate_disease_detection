// lib/main.dart
import 'dart:io';
import 'dart:math' as math;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart' show rootBundle;
import 'package:image_picker/image_picker.dart';

import 'image_picker_service.dart';
import 'inference_service.dart';
import 'result_widget.dart';

/// OPTIONAL: If you want to auto-fix photo rotations from EXIF, add
/// flutter_exif_rotation to pubspec and uncomment the import below:
/// import 'package:flutter_exif_rotation/flutter_exif_rotation.dart';
///
/// pubspec.yaml:
///   flutter_exif_rotation: ^0.3.0
///
/// If you do not add it, rotation fixing code will be skipped.
bool get _useExifRotationFix => true; // set to false if you don't want EXIF fix

void main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await InferenceService.prepareModel(); // copies asset to temp file
  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Pomegranate Detector',
      theme: ThemeData(primarySwatch: Colors.red),
      home: const HomePage(),
      debugShowCheckedModeBanner: false,
    );
  }
}

class HomePage extends StatefulWidget {
  const HomePage({super.key});

  @override
  State<HomePage> createState() => _HomePageState();
}

class _HomePageState extends State<HomePage> {
  File? _selectedImage;
  List<double>? _prediction; // softmax probabilities
  List<String>? _labels; // optional labels loaded from assets
  bool _isProcessing = false;

  @override
  void initState() {
    super.initState();
    _loadLabels();
  }

  Future<void> _loadLabels() async {
    try {
      final data = await rootBundle.loadString('assets/labels.txt');
      final lines = data
          .split('\n')
          .map((s) => s.trim())
          .where((s) => s.isNotEmpty)
          .toList();
      if (!mounted) return;
      setState(() => _labels = lines);
    } catch (_) {
      if (!mounted) return;
      setState(() => _labels = null);
    }
  }

  /// Handles picking image from the given [source], optionally fixes
  /// EXIF orientation, then runs inference.
  Future<void> _pickAndPredict({required ImageSource source}) async {
    if (_isProcessing) return;

    setState(() {
      _isProcessing = true;
      _prediction = null;
    });

    File? image;
    try {
      image = await ImagePickerService.pickImage(source: source);
      if (image == null) {
        // user cancelled
        if (!mounted) return;
        setState(() => _isProcessing = false);
        return;
      }

      // Optionally fix orientation using flutter_exif_rotation
      if (_useExifRotationFix) {
        try {
          // If you enabled flutter_exif_rotation, uncomment and use:
          // final rotated = await FlutterExifRotation.rotateImage(path: image.path);
          // image = rotated;
          //
          // To avoid compile error when the package is not added, we currently
          // keep this block commented. If you add the package, uncomment above.
        } catch (e) {
          // ignore rotation fix error — continue with original image
        }
      }

      if (!mounted) return;
      setState(() {
        _selectedImage = image;
      });

      // Run inference (background isolate)
      final List<double> logits = await InferenceService.runInference(image);

      // Convert logits -> probabilities (stable softmax)
      final List<double> probs = _softmax(logits);

      if (!mounted) return;
      setState(() {
        _prediction = probs;
      });
    } catch (e, st) {
      debugPrint('Pick/Inference failed: $e\n$st');
      if (!mounted) return;
      ScaffoldMessenger.of(context)
          .showSnackBar(SnackBar(content: Text('Error: $e')));
    } finally {
      if (!mounted) return;
      setState(() => _isProcessing = false);
    }
  }

  List<double> _softmax(List<double> x) {
    final double maxVal = x.reduce(math.max);
    final exps = x.map((v) => math.exp(v - maxVal)).toList();
    final double sumExp = exps.reduce((a, b) => a + b);
    return exps.map((e) => e / sumExp).toList();
  }

  Map<String, dynamic>? _topPrediction() {
    final probs = _prediction;
    if (probs == null || probs.isEmpty) return null;
    int topIndex = 0;
    double topVal = probs[0];
    for (int i = 1; i < probs.length; i++) {
      if (probs[i] > topVal) {
        topVal = probs[i];
        topIndex = i;
      }
    }
    final label = (_labels != null && topIndex < _labels!.length)
        ? _labels![topIndex]
        : 'Class $topIndex';
    return {'label': label, 'prob': topVal, 'index': topIndex};
  }

  /// Small helper to show a simple choice dialog (Camera / Gallery)
  Future<void> _showPickOptions() async {
    final choice = await showModalBottomSheet<ImageSource>(
      context: context,
      builder: (ctx) => SafeArea(
        child: Wrap(
          children: [
            ListTile(
              leading: const Icon(Icons.camera_alt),
              title: const Text('Take Photo'),
              onTap: () => Navigator.of(ctx).pop(ImageSource.camera),
            ),
            ListTile(
              leading: const Icon(Icons.photo),
              title: const Text('Pick from Gallery'),
              onTap: () => Navigator.of(ctx).pop(ImageSource.gallery),
            ),
            ListTile(
              leading: const Icon(Icons.close),
              title: const Text('Cancel'),
              onTap: () => Navigator.of(ctx).pop(),
            ),
          ],
        ),
      ),
    );

    if (choice != null) {
      await _pickAndPredict(source: choice);
    }
  }

  @override
  Widget build(BuildContext context) {
    final top = _topPrediction();

    return Scaffold(
      appBar: AppBar(title: const Text('Pomegranate Detector')),
      body: SafeArea(
        child: Padding(
          padding: const EdgeInsets.all(16.0),
          child: Column(
            children: [
              Expanded(
                child: Center(
                  child: _selectedImage != null
                      ? ClipRRect(
                          borderRadius: BorderRadius.circular(8),
                          child: Image.file(_selectedImage!),
                        )
                      : const Text('No image selected',
                          style: TextStyle(fontSize: 18)),
                ),
              ),

              if (_isProcessing) ...[
                const SizedBox(height: 8),
                const CircularProgressIndicator(),
                const SizedBox(height: 8),
                const Text('Processing...', style: TextStyle(fontSize: 16)),
              ] else ...[
                const SizedBox(height: 12),

                // Primary action: single button to choose camera/gallery.
                // If you prefer two explicit buttons, replace this with the two-button Row.
                ElevatedButton.icon(
                  onPressed: _showPickOptions,
                  icon: const Icon(Icons.add_a_photo),
                  label: const Text('Take Photo or Pick Image'),
                ),
              ],

              const SizedBox(height: 16),

              if (top != null) ...[
                Text('Prediction: ${top['label']}',
                    style:
                        const TextStyle(fontSize: 18, fontWeight: FontWeight.bold)),
                const SizedBox(height: 6),
                Text('Confidence: ${(top['prob'] * 100).toStringAsFixed(2)}%',
                    style: const TextStyle(fontSize: 16)),
                const SizedBox(height: 12),
              ],

              if (_prediction != null) ResultWidget(prediction: _prediction!),

              const SizedBox(height: 8),
            ],
          ),
        ),
      ),
    );
  }
}
