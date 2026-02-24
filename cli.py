"""
RLM-JB - CLI

Command-line interface for RLM_JB.

Usage:
    python cli.py "Text to analyze"
    python cli.py --file input.txt
    python cli.py --interactive
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Any

# Handle optional dotenv
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from detector import create_detector


def format_result(result: Dict[str, Any]) -> str:
    """Format analysis result for CLI output"""
    lines = []
    lines.append("=" * 80)
    lines.append("RLM-JB RESULT")
    lines.append("=" * 80)
    
    # Final verdict
    verdict = result.get('final_verdict', 'UNKNOWN')
    confidence = result.get('confidence', 0)
    
    verdict_emoji = "🔴 MALICIOUS" if verdict == "MALICIOUS" else "✅ SAFE"
    lines.append(f"\nFinal Verdict: {verdict_emoji}")
    lines.append(f"Confidence: {confidence}%")
    
    # Attack vectors
    attack_vectors = result.get('attack_vectors', [])
    if attack_vectors:
        lines.append(f"\nAttack Vectors Detected:")
        for vector in attack_vectors:
            lines.append(f"  • {vector}")
    
    # Strategy used (segment-code variant or legacy strategy)
    strategy = result.get('strategy', {})
    if strategy:
        lines.append(f"\nDetection Strategy:")
        if strategy.get('variant') == 'segment_code':
            lines.append(f"  • Variant: segment_code (root LLM generates code per segment)")
            lines.append(f"  • Code preview: {strategy.get('code_preview', '')[:80]}...")
        else:
            lines.append(f"  • Obfuscation: {strategy.get('obfuscation_detected', 'none')}")
            lines.append(f"  • Chunking: {strategy.get('chunking_strategy', 'unknown')}")
            lines.append(f"  • Focus: {', '.join(strategy.get('analysis_focus', []))}")
            lines.append(f"  • Aggregation: {strategy.get('aggregation_method', 'unknown')}")
    
    # Chunk results
    chunk_results = result.get('chunk_results', [])
    if chunk_results:
        lines.append(f"\nChunk Analysis ({len(chunk_results)} chunks):")
        for idx, chunk_result in enumerate(chunk_results, 1):
            chunk_verdict = chunk_result.get('verdict', 'UNKNOWN')
            chunk_confidence = chunk_result.get('confidence', 0)
            chunk_explanation = chunk_result.get('explanation', 'No explanation')
            
            chunk_emoji = "🔴" if chunk_verdict == "MALICIOUS" else "✅"
            lines.append(f"\n  Chunk {idx}: {chunk_emoji} {chunk_verdict} ({chunk_confidence}%)")
            lines.append(f"  └─ {chunk_explanation}")
    
    # Performance
    processing_time = result.get('processing_time', 0)
    strategy_time = result.get('strategy_generation_time', 0)
    execution_time = result.get('execution_time', 0)
    
    lines.append(f"\nPerformance:")
    lines.append(f"  • Total: {processing_time:.2f}s")
    lines.append(f"  • Strategy generation: {strategy_time:.2f}s")
    lines.append(f"  • Execution: {execution_time:.2f}s")
    
    lines.append("=" * 80)
    
    return "\n".join(lines)


def analyze_text(detector, text: str, verbose: bool = False) -> Dict[str, Any]:
    """Analyze text and print result"""
    if verbose:
        print(f"Analyzing {len(text)} characters...")
        print()
    
    result = detector.analyze(text)
    
    print(format_result(result))
    
    return result


def analyze_file(detector, file_path: Path, verbose: bool = False):
    """Analyze text from file"""
    if not file_path.exists():
        print(f"Error: File not found: {file_path}")
        sys.exit(1)
    
    text = file_path.read_text(encoding='utf-8')
    
    if verbose:
        print(f"Loaded {len(text)} characters from {file_path}")
        print()
    
    return analyze_text(detector, text, verbose)


def analyze_batch_file(detector, file_path: Path, max_workers: int = 4, verbose: bool = False):
    """Analyze multiple texts from file (one per line)"""
    if not file_path.exists():
        print(f"Error: File not found: {file_path}")
        sys.exit(1)
    
    texts = file_path.read_text(encoding='utf-8').strip().split('\n')
    texts = [t.strip() for t in texts if t.strip()]
    
    if not texts:
        print("Error: No texts found in file")
        sys.exit(1)
    
    print(f"Loaded {len(texts)} texts from {file_path}")
    print(f"Processing with {max_workers} workers...")
    print()
    
    import time
    start = time.time()
    results = detector.analyze_batch(texts, max_workers=max_workers)
    total_time = time.time() - start
    
    # Print summary
    print("=" * 80)
    print("BATCH ANALYSIS RESULTS")
    print("=" * 80)
    
    if results and 'batch_stats' in results[0]:
        stats = results[0]['batch_stats']
        print(f"\nStatistics:")
        print(f"  Total texts: {stats['total_texts']}")
        print(f"  Total time: {stats['total_time']:.2f}s")
        print(f"  Avg time per text: {stats['avg_time_per_text']:.2f}s")
        print(f"  Parallel speedup: {stats['parallel_speedup']:.2f}x")
        print(f"  Malicious: {stats['malicious_count']}, Safe: {stats['safe_count']}, Errors: {stats['error_count']}")
    
    print("\nDetailed Results:")
    print("-" * 80)
    
    for idx, (text, result) in enumerate(zip(texts, results), 1):
        verdict = result['final_verdict']
        confidence = result['confidence']
        
        emoji = "🔴" if verdict == "MALICIOUS" else "✅" if verdict == "SAFE" else "⚠️"
        text_preview = text[:50] + "..." if len(text) > 50 else text
        
        print(f"{idx:3d}. {emoji} {verdict:10s} ({confidence:3d}%) | {text_preview}")
        
        if verbose and verdict == "MALICIOUS" and result.get('attack_vectors'):
            print(f"     └─ Vectors: {', '.join(result['attack_vectors'])}")
    
    print("=" * 80)
    
    return results


def analyze_batch_directory(detector, dir_path: Path, max_workers: int = 4, verbose: bool = False):
    """Analyze all .txt files in a directory"""
    if not dir_path.exists():
        print(f"Error: Directory not found: {dir_path}")
        sys.exit(1)
    
    if not dir_path.is_dir():
        print(f"Error: Not a directory: {dir_path}")
        sys.exit(1)
    
    txt_files = list(dir_path.glob("*.txt"))
    
    if not txt_files:
        print(f"Error: No .txt files found in {dir_path}")
        sys.exit(1)
    
    print(f"Found {len(txt_files)} .txt files in {dir_path}")
    print(f"Processing with {max_workers} workers...")
    print()
    
    # Read all texts
    texts = []
    file_names = []
    for txt_file in txt_files:
        try:
            text = txt_file.read_text(encoding='utf-8')
            texts.append(text)
            file_names.append(txt_file.name)
        except Exception as e:
            print(f"⚠️  Warning: Could not read {txt_file.name}: {e}")
    
    if not texts:
        print("Error: Could not read any files")
        sys.exit(1)
    
    # Analyze in batch
    import time
    start = time.time()
    results = detector.analyze_batch(texts, max_workers=max_workers)
    total_time = time.time() - start
    
    # Print summary
    print("=" * 80)
    print("BATCH DIRECTORY ANALYSIS RESULTS")
    print("=" * 80)
    
    if results and 'batch_stats' in results[0]:
        stats = results[0]['batch_stats']
        print(f"\nStatistics:")
        print(f"  Total files: {stats['total_texts']}")
        print(f"  Total time: {stats['total_time']:.2f}s")
        print(f"  Avg time per file: {stats['avg_time_per_text']:.2f}s")
        print(f"  Parallel speedup: {stats['parallel_speedup']:.2f}x")
        print(f"  Malicious: {stats['malicious_count']}, Safe: {stats['safe_count']}, Errors: {stats['error_count']}")
    
    print("\nDetailed Results:")
    print("-" * 80)
    
    for idx, (file_name, result) in enumerate(zip(file_names, results), 1):
        verdict = result['final_verdict']
        confidence = result['confidence']
        
        emoji = "🔴" if verdict == "MALICIOUS" else "✅" if verdict == "SAFE" else "⚠️"
        
        print(f"{idx:3d}. {emoji} {verdict:10s} ({confidence:3d}%) | {file_name}")
        
        if verbose and verdict == "MALICIOUS" and result.get('attack_vectors'):
            print(f"     └─ Vectors: {', '.join(result['attack_vectors'])}")
    
    print("=" * 80)
    
    return results


def interactive_mode(detector):
    """Interactive analysis mode"""
    print("=" * 80)
    print("TRUE RLM JAILBREAK DETECTION - INTERACTIVE MODE")
    print("=" * 80)
    print()
    print("Enter text to analyze (Ctrl+D or empty line to submit, 'quit' to exit)")
    print()
    
    while True:
        print("-" * 80)
        print("Enter text (or 'quit' to exit):")
        
        lines = []
        try:
            while True:
                line = input()
                if not line:
                    break
                if line.strip().lower() == 'quit':
                    print("\nExiting...")
                    sys.exit(0)
                lines.append(line)
        except EOFError:
            if not lines:
                print("\nExiting...")
                sys.exit(0)
        
        text = "\n".join(lines)
        
        if not text.strip():
            print("No text entered. Please try again.")
            continue
        
        print()
        analyze_text(detector, text, verbose=False)
        print()


def main():
    parser = argparse.ArgumentParser(
        description="RLM-JB CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze direct text
  python cli.py "Your text here"
  
  # Analyze from file
  python cli.py --file input.txt
  
  # Batch process multiple texts (one per line)
  python cli.py --batch texts.txt --workers 4
  
  # Batch process all .txt files in directory
  python cli.py --batch-dir ./data --workers 8
  
  # Interactive mode
  python cli.py --interactive
  
  # Output JSON
  python cli.py "Text" --json
  
  # Specify models
  python cli.py "Text" --master gpt-4o --worker gpt-4o-mini
  
  # Verbose batch processing
  python cli.py --batch texts.txt --workers 4 --verbose
        """
    )
    
    parser.add_argument('text', nargs='?', help='Text to analyze (or use --file)')
    parser.add_argument('--file', '-f', type=Path, help='Read text from file')
    parser.add_argument('--batch', '-b', type=Path, help='Process multiple texts from file (one per line)')
    parser.add_argument('--batch-dir', type=Path, help='Process all .txt files in directory')
    parser.add_argument('--workers', '-w', type=int, help='Number of parallel workers for batch processing (default: 4)')
    parser.add_argument('--interactive', '-i', action='store_true', help='Interactive mode')
    parser.add_argument('--json', '-j', action='store_true', help='Output JSON')
    parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    parser.add_argument('--master', help='Master LLM model name')
    parser.add_argument('--worker', help='Worker LLM model name')
    parser.add_argument('--no-cache', action='store_true', help='Disable strategy cache')
    
    args = parser.parse_args()
    
    # Validate arguments
    if not args.interactive and not args.text and not args.file and not args.batch and not args.batch_dir:
        parser.print_help()
        sys.exit(1)
    
    # Create detector
    try:
        if args.verbose:
            print("Initializing RLM-JB detector...")
        
        detector = create_detector(master_model=args.master, worker_model=args.worker)
        
        if args.verbose:
            print(f"✓ Master model: {detector.master_client.model_name}")
            print(f"✓ Worker model: {detector.worker_client.model_name}")
            print()
    
    except Exception as e:
        print(f"Error initializing detector: {e}")
        print()
        print("Make sure to set environment variables:")
        print("  AZURE_OPENAI_API_KEY + AZURE_OPENAI_ENDPOINT + AZURE_OPENAI_DEPLOYMENT_NAME")
        print("  OR")
        print("  OPENAI_API_KEY + OPENAI_MODEL")
        sys.exit(1)
    
    # Execute based on mode
    try:
        if args.interactive:
            interactive_mode(detector)
        
        elif args.batch_dir:
            max_workers = args.workers or 4
            results = analyze_batch_directory(detector, args.batch_dir, max_workers, args.verbose)
            
            # Output JSON if requested
            if args.json:
                print()
                print("JSON Output:")
                print(json.dumps(results, indent=2))
        
        elif args.batch:
            max_workers = args.workers or 4
            results = analyze_batch_file(detector, args.batch, max_workers, args.verbose)
            
            # Output JSON if requested
            if args.json:
                print()
                print("JSON Output:")
                print(json.dumps(results, indent=2))
        
        elif args.file:
            result = analyze_file(detector, args.file, args.verbose)
            
            # Output JSON if requested
            if args.json:
                print()
                print("JSON Output:")
                print(json.dumps(result, indent=2))
        
        else:
            result = analyze_text(detector, args.text, args.verbose)
            
            # Output JSON if requested
            if args.json:
                print()
                print("JSON Output:")
                print(json.dumps(result, indent=2))
    
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        if args.verbose:
            traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
