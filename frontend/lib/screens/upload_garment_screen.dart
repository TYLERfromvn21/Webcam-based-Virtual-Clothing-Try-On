import 'dart:typed_data';

import 'package:file_picker/file_picker.dart';
import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../models/garment.dart';
import '../services/backend_client.dart';
import '../state/tryon_controller.dart';

/// Phase 2: pick a photo (with people/objects), extract the garment, add it to the wardrobe.
class UploadGarmentScreen extends StatefulWidget {
  const UploadGarmentScreen({super.key});

  @override
  State<UploadGarmentScreen> createState() => _UploadGarmentScreenState();
}

class _UploadGarmentScreenState extends State<UploadGarmentScreen> {
  Uint8List? _bytes;
  String _filename = 'photo.jpg';
  String _category = 'top';
  String _source = 'person';
  final _nameController = TextEditingController();
  bool _busy = false;
  String? _error;
  Garment? _result;

  Future<void> _pick() async {
    final picked = await FilePicker.platform
        .pickFiles(type: FileType.image, withData: true);
    if (!mounted || picked == null || picked.files.isEmpty) return;
    final f = picked.files.first;
    setState(() {
      _bytes = f.bytes;
      _filename = f.name;
      _result = null;
      _error = null;
    });
  }

  Future<void> _extract() async {
    if (_bytes == null) return;
    setState(() {
      _busy = true;
      _error = null;
    });
    try {
      final garment =
          await context.read<TryOnController>().backend.extractGarment(
                bytes: _bytes!,
                filename: _filename,
                category: _category,
                name: _nameController.text.trim(),
                source: _source,
              );
      if (mounted) setState(() => _result = garment);
    } on BackendException catch (e) {
      if (mounted) setState(() => _error = e.message);
    } catch (e) {
      if (mounted) setState(() => _error = 'Could not reach the backend: $e');
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  @override
  void dispose() {
    _nameController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Add clothes from a photo')),
      body: Padding(
        padding: const EdgeInsets.all(20),
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Expanded(
              child: Column(
                children: [
                  Expanded(
                    child: Container(
                      decoration: BoxDecoration(
                        border:
                            Border.all(color: Theme.of(context).dividerColor),
                        borderRadius: BorderRadius.circular(12),
                      ),
                      child: _bytes == null
                          ? const Center(child: Text('No photo selected'))
                          : ClipRRect(
                              borderRadius: BorderRadius.circular(12),
                              child: Image.memory(_bytes!, fit: BoxFit.contain),
                            ),
                    ),
                  ),
                  const SizedBox(height: 12),
                  OutlinedButton.icon(
                    onPressed: _busy ? null : _pick,
                    icon: const Icon(Icons.photo_library_outlined),
                    label: const Text('Choose photo'),
                  ),
                ],
              ),
            ),
            const SizedBox(width: 24),
            SizedBox(
              width: 320,
              child: ListView(
                children: [
                  Text('Photo type',
                      style: Theme.of(context).textTheme.titleSmall),
                  const SizedBox(height: 8),
                  SegmentedButton<String>(
                    segments: const [
                      ButtonSegment(
                          value: 'person', label: Text('On a person')),
                      ButtonSegment(
                          value: 'product', label: Text('Garment only')),
                    ],
                    selected: {_source},
                    onSelectionChanged:
                        _busy ? null : (s) => setState(() => _source = s.first),
                  ),
                  const SizedBox(height: 8),
                  Text(
                    _source == 'person'
                        ? 'Choose this when someone is wearing the item, including photos on a white background.'
                        : 'Choose this for a flat lay, hanger photo on a plain background, or transparent PNG.',
                  ),
                  const SizedBox(height: 16),
                  Text('Which garment should be extracted?',
                      style: Theme.of(context).textTheme.titleSmall),
                  const SizedBox(height: 8),
                  SegmentedButton<String>(
                    segments: const [
                      ButtonSegment(
                          value: 'top',
                          label: Text('Top'),
                          icon: Icon(Icons.checkroom)),
                      ButtonSegment(
                          value: 'bottom',
                          label: Text('Bottom'),
                          icon: Icon(Icons.dry_cleaning)),
                    ],
                    selected: {_category},
                    onSelectionChanged: _busy
                        ? null
                        : (s) => setState(() => _category = s.first),
                  ),
                  const SizedBox(height: 16),
                  TextField(
                    controller: _nameController,
                    decoration: const InputDecoration(
                        labelText: 'Name (optional)',
                        border: OutlineInputBorder()),
                  ),
                  const SizedBox(height: 16),
                  FilledButton.icon(
                    onPressed: (_bytes == null || _busy) ? null : _extract,
                    icon: _busy
                        ? const SizedBox(
                            width: 16,
                            height: 16,
                            child: CircularProgressIndicator(strokeWidth: 2))
                        : const Icon(Icons.auto_fix_high),
                    label: Text(_busy ? 'Extracting...' : 'Extract and add'),
                  ),
                  const SizedBox(height: 12),
                  if (_error != null)
                    Card(
                      color: Theme.of(context).colorScheme.errorContainer,
                      child: Padding(
                          padding: const EdgeInsets.all(12),
                          child: Text(_error!)),
                    ),
                  if (_result != null) ...[
                    Text('Added to your wardrobe:',
                        style: Theme.of(context).textTheme.titleSmall),
                    const SizedBox(height: 8),
                    Container(
                      height: 180,
                      width: double.infinity,
                      color:
                          Theme.of(context).colorScheme.surfaceContainerHighest,
                      child:
                          Image.network(_result!.imageUrl, fit: BoxFit.contain),
                    ),
                    const SizedBox(height: 8),
                    FilledButton.tonal(
                        onPressed: () => Navigator.of(context).pop(),
                        child: const Text('Back to try-on')),
                  ],
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }
}
