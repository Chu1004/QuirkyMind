#!/usr/bin/env python3
"""
Convert GL dataset from MCQ format to QuirkyMind training format

Input format (CSV):
- persona_id: ID of the persona
- backstory: Persona description (e.g., "The respondent identifies as Conservative...")
- MCQ: Question text
- options: List of answer options
- label: Index of the correct answer (0-indexed)
- summary: Natural language answer

Output format (JSON):
[
  {
    "persona": "backstory text",
    "question": "MCQ question",
    "answer": "summary (natural language answer)"
  }
]
"""

import pandas as pd
import json
import ast
import argparse
from pathlib import Path
from typing import List, Dict
from collections import defaultdict


def parse_options(options_str: str) -> List[str]:
    """Parse options string to list"""
    try:
        return ast.literal_eval(options_str)
    except:
        return []


def convert_csv_to_quirkymind(
    input_csv: str,
    output_json: str,
    use_summary: bool = True,
    max_samples: int = None
):
    """
    Convert GL CSV to QuirkyMind JSON format
    
    Args:
        input_csv: Path to input CSV file
        output_json: Path to output JSON file
        use_summary: If True, use 'summary' as answer; otherwise use options[label]
        max_samples: Maximum number of samples to convert (None for all)
    """
    print(f"Reading {input_csv}...")
    df = pd.read_csv(input_csv)
    
    print(f"Total rows: {len(df)}")
    
    # Convert to QuirkyMind format
    quirkymind_data = []
    
    for idx, row in df.iterrows():
        if max_samples and idx >= max_samples:
            break
        
        # Get persona (backstory)
        persona = row['backstory']
        
        # Get question
        question = row['MCQ']
        
        # Get answer
        if use_summary:
            # Use the natural language summary as answer
            answer = row['summary']
        else:
            # Use the selected option as answer
            options = parse_options(row['options'])
            label = int(row['label'])
            if label < len(options):
                answer = options[label]
            else:
                answer = row['summary']  # Fallback to summary
        
        quirkymind_data.append({
            "persona": persona,
            "question": question,
            "answer": answer
        })
    
    # Save to JSON
    output_path = Path(output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(quirkymind_data, f, indent=2, ensure_ascii=False)
    
    print(f"✓ Converted {len(quirkymind_data)} samples to {output_json}")
    
    return quirkymind_data


def split_by_persona(
    data: List[Dict],
    train_ratio: float = 0.8
) -> tuple:
    """
    Split data by persona_id to avoid data leakage
    (Ensure same persona doesn't appear in both train and val)
    """
    # Group by persona
    persona_groups = defaultdict(list)
    for item in data:
        persona_groups[item['persona']].append(item)
    
    # Split personas
    personas = list(persona_groups.keys())
    n_train = int(len(personas) * train_ratio)
    
    train_personas = personas[:n_train]
    val_personas = personas[n_train:]
    
    # Collect data
    train_data = []
    val_data = []
    
    for persona in train_personas:
        train_data.extend(persona_groups[persona])
    
    for persona in val_personas:
        val_data.extend(persona_groups[persona])
    
    print(f"\nSplit by persona:")
    print(f"  Train personas: {len(train_personas)}")
    print(f"  Val personas: {len(val_personas)}")
    print(f"  Train samples: {len(train_data)}")
    print(f"  Val samples: {len(val_data)}")
    
    return train_data, val_data


def analyze_dataset(csv_path: str):
    """Analyze the dataset structure"""
    df = pd.read_csv(csv_path)
    
    print("\n" + "="*50)
    print("Dataset Analysis")
    print("="*50)
    print(f"Total samples: {len(df)}")
    print(f"\nColumns: {df.columns.tolist()}")
    print(f"\nNumber of unique personas: {df['persona_id'].nunique()}")
    print(f"Average questions per persona: {len(df) / df['persona_id'].nunique():.1f}")
    
    # Sample data
    print("\n" + "-"*50)
    print("Sample data:")
    print("-"*50)
    sample = df.iloc[0]
    print(f"Persona: {sample['backstory'][:100]}...")
    print(f"Question: {sample['MCQ']}")
    print(f"Options: {sample['options'][:100]}...")
    print(f"Label: {sample['label']}")
    print(f"Summary: {sample['summary']}")
    
    # Check summary quality
    print("\n" + "-"*50)
    print("Answer type analysis:")
    print("-"*50)
    print(f"Rows with summary: {df['summary'].notna().sum()}")
    print(f"Average summary length: {df['summary'].str.len().mean():.1f} chars")


def main():
    parser = argparse.ArgumentParser(description='Convert GL dataset to QuirkyMind format')
    
    parser.add_argument('--input', type=str, required=True,
                       help='Input CSV file path')
    parser.add_argument('--output_dir', type=str, default='./data',
                       help='Output directory for JSON files')
    parser.add_argument('--train_ratio', type=float, default=0.8,
                       help='Train/val split ratio (default: 0.8)')
    parser.add_argument('--use_summary', action='store_true', default=True,
                       help='Use summary as answer (default: True)')
    parser.add_argument('--max_samples', type=int, default=None,
                       help='Maximum number of samples to convert (for testing)')
    parser.add_argument('--analyze_only', action='store_true',
                       help='Only analyze the dataset without conversion')
    parser.add_argument('--split_by_persona', action='store_true', default=True,
                       help='Split by persona to avoid data leakage (default: True)')
    
    args = parser.parse_args()
    
    # Analyze dataset
    analyze_dataset(args.input)
    
    if args.analyze_only:
        return
    
    print("\n" + "="*50)
    print("Converting dataset")
    print("="*50)
    
    # Convert full dataset
    all_data = convert_csv_to_quirkymind(
        input_csv=args.input,
        output_json=f"{args.output_dir}/all_data.json",
        use_summary=args.use_summary,
        max_samples=args.max_samples
    )
    
    # Split data
    if args.split_by_persona:
        train_data, val_data = split_by_persona(all_data, args.train_ratio)
    else:
        # Simple random split
        split_idx = int(len(all_data) * args.train_ratio)
        train_data = all_data[:split_idx]
        val_data = all_data[split_idx:]
        print(f"\nSimple split:")
        print(f"  Train samples: {len(train_data)}")
        print(f"  Val samples: {len(val_data)}")
    
    # Save splits
    with open(f"{args.output_dir}/train_stage1.json", 'w', encoding='utf-8') as f:
        json.dump(train_data, f, indent=2, ensure_ascii=False)
    
    with open(f"{args.output_dir}/val_stage1.json", 'w', encoding='utf-8') as f:
        json.dump(val_data, f, indent=2, ensure_ascii=False)
    
    # For Stage 2, use the same data (or you can prepare different data)
    with open(f"{args.output_dir}/train_stage2.json", 'w', encoding='utf-8') as f:
        json.dump(train_data, f, indent=2, ensure_ascii=False)
    
    with open(f"{args.output_dir}/val_stage2.json", 'w', encoding='utf-8') as f:
        json.dump(val_data, f, indent=2, ensure_ascii=False)
    
    print("\n" + "="*50)
    print("Conversion Complete!")
    print("="*50)
    print(f"Output files created in {args.output_dir}:")
    print(f"  - train_stage1.json ({len(train_data)} samples)")
    print(f"  - val_stage1.json ({len(val_data)} samples)")
    print(f"  - train_stage2.json ({len(train_data)} samples)")
    print(f"  - val_stage2.json ({len(val_data)} samples)")
    
    # Preview
    print("\n" + "-"*50)
    print("Sample converted data:")
    print("-"*50)
    print(json.dumps(train_data[0], indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()