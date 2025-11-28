import 'package:flutter/material.dart';

class ResultWidget extends StatelessWidget {
  final List<double> prediction;

  const ResultWidget({super.key, required this.prediction});

  @override
  Widget build(BuildContext context) {
    return Column(
      children: [
        Text('Prediction:'),
        for (int i = 0; i < prediction.length; i++)
          Text('Class $i: ${prediction[i].toStringAsFixed(3)}'),
      ],
    );
  }
}
