import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../models/garment.dart';
import '../state/tryon_controller.dart';

/// Wardrobe side panel: tops and bottoms, tap to wear, tap again to remove.
class GarmentGallery extends StatelessWidget {
  const GarmentGallery({super.key});

  @override
  Widget build(BuildContext context) {
    final c = context.watch<TryOnController>();
    final tops = c.garments.where((g) => g.category == 'top').toList();
    final bottoms = c.garments.where((g) => g.category == 'bottom').toList();
    return ListView(
      padding: const EdgeInsets.all(12),
      children: [
        _Section(title: 'Tops', items: tops, selectedId: c.topId, category: 'top'),
        const SizedBox(height: 16),
        _Section(title: 'Bottoms', items: bottoms, selectedId: c.bottomId, category: 'bottom'),
        if (c.garments.isEmpty)
          const Padding(
            padding: EdgeInsets.only(top: 24),
            child: Text('No garments yet. Run scripts/generate_sample_garments.py '
                'or add clothes from a photo.'),
          ),
      ],
    );
  }
}

class _Section extends StatelessWidget {
  const _Section({
    required this.title,
    required this.items,
    required this.selectedId,
    required this.category,
  });

  final String title;
  final List<Garment> items;
  final String? selectedId;
  final String category;

  @override
  Widget build(BuildContext context) {
    final c = context.read<TryOnController>();
    final scheme = Theme.of(context).colorScheme;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Text(title, style: Theme.of(context).textTheme.titleMedium),
        const SizedBox(height: 8),
        Wrap(
          spacing: 8,
          runSpacing: 8,
          children: [
            for (final g in items)
              GestureDetector(
                onTap: () => c.selectGarment(g.id == selectedId ? null : g, category),
                onLongPress: g.isUser ? () => c.deleteGarment(g) : null,
                child: Tooltip(
                  message: g.isUser ? '${g.name} (long-press to delete)' : g.name,
                  child: Container(
                    width: 84,
                    height: 84,
                    padding: const EdgeInsets.all(6),
                    decoration: BoxDecoration(
                      color: scheme.surfaceContainerHighest,
                      borderRadius: BorderRadius.circular(12),
                      border: Border.all(
                        color: g.id == selectedId ? scheme.primary : Colors.transparent,
                        width: 2,
                      ),
                    ),
                    child: Image.network(g.imageUrl, fit: BoxFit.contain,
                        errorBuilder: (_, __, ___) => const Icon(Icons.broken_image)),
                  ),
                ),
              ),
          ],
        ),
      ],
    );
  }
}
