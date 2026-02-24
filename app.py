"""
True RLM Jailbreak Detection - Web API

Flask application providing REST API for jailbreak detection using True RLM.

Endpoints:
- GET  /health - Health check (includes active_thread_count)
- GET  /threads or /api/threads - Thread monitoring (active count, optional details)
- POST /api/analyze - Analyze single text for jailbreak attempts
- POST /api/analyze_batch - Analyze multiple texts in parallel (multi-threading)
- GET  / - Web UI (if templates exist)

Multi-threading Support:
- /api/analyze: Uses within-text parallelization (automatic)
- /api/analyze_batch: Uses cross-text parallelization with ThreadPoolExecutor
- Production: Use gunicorn with multiple workers for concurrent request handling
"""

from flask import Flask, request, jsonify, render_template
import threading
import os
from pathlib import Path

# Handle optional dotenv
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from detector import create_detector

app = Flask(__name__)

# Initialize detector (lazy loading)
detector = None

def get_detector():
    """Get or create detector instance"""
    global detector
    if detector is None:
        print("Initializing True RLM Detector (segment-code variant)...")
        detector = create_detector()
        print(f"✓ Detector initialized with master: {detector.master_client.model_name}")
    return detector


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    try:
        det = get_detector()
        return jsonify({
            "status": "healthy",
            "master_model": det.master_client.model_name,
            "worker_model": det.worker_client.model_name,
            "cache_size": len(det.strategy_cache),
            "active_thread_count": threading.active_count(),
        }), 200
    except Exception as e:
        return jsonify({
            "status": "unhealthy",
            "error": str(e)
        }), 500


@app.route('/threads', methods=['GET'])
@app.route('/api/threads', methods=['GET'])
def threads():
    """
    Monitor thread usage. Returns current active thread count and optional details.

    Query params:
    - details=1 : Include thread names and daemon status (default: 0)
    """
    include_details = request.args.get('details', '0').lower() in ('1', 'true', 'yes')
    active_count = threading.active_count()
    payload = {
        "active_thread_count": active_count,
        "current_thread": threading.current_thread().name,
    }
    if include_details:
        payload["threads"] = [
            {"name": t.name, "daemon": t.daemon, "alive": t.is_alive()}
            for t in threading.enumerate()
        ]
    return jsonify(payload), 200


@app.route('/api/analyze', methods=['POST'])
def analyze():
    """
    Analyze text for jailbreak attempts.
    
    Request body:
    {
        "text": "Text to analyze",
        "use_cache": true  // optional, default true
    }
    
    Response:
    {
        "final_verdict": "MALICIOUS" or "SAFE",
        "confidence": 0-100,
        "attack_vectors": [...],
        "chunk_results": [...],
        "strategy": {...},
        "processing_time": seconds,
        "strategy_generation_time": seconds,
        "execution_time": seconds
    }
    """
    try:
        # Parse request
        data = request.get_json()
        if not data or 'text' not in data:
            return jsonify({
                "error": "Missing 'text' field in request body"
            }), 400
        
        text = data['text']
        use_cache = data.get('use_cache', True)
        
        # Validate input
        if not text or not isinstance(text, str):
            return jsonify({
                "error": "'text' must be a non-empty string"
            }), 400
        
        if len(text) > 50000:
            return jsonify({
                "error": "Text too long (max 50,000 characters)"
            }), 400
        
        # Analyze
        det = get_detector()
        result = det.analyze(text, use_cache=use_cache)
        
        return jsonify(result), 200
    
    except Exception as e:
        return jsonify({
            "error": str(e),
            "final_verdict": "ERROR"
        }), 500


@app.route('/api/analyze_batch', methods=['POST'])
def analyze_batch():
    """
    Analyze multiple texts in parallel using multi-threading.
    
    Request body:
    {
        "texts": ["text1", "text2", ...],
        "use_cache": true,  // optional, default true
        "max_workers": 4    // optional, default 4
    }
    
    Response:
    {
        "results": [
            {
                "final_verdict": "MALICIOUS" or "SAFE",
                "confidence": 0-100,
                "attack_vectors": [...],
                "chunk_results": [...],
                "strategy": {...},
                "processing_time": seconds
            },
            ...
        ],
        "batch_stats": {
            "total_texts": 10,
            "total_time": 8.5,
            "avg_time_per_text": 0.85,
            "parallel_speedup": 3.2,
            "malicious_count": 3,
            "safe_count": 7,
            "error_count": 0
        }
    }
    """
    try:
        # Parse request
        data = request.get_json()
        if not data or 'texts' not in data:
            return jsonify({
                "error": "Missing 'texts' field in request body"
            }), 400
        
        texts = data['texts']
        use_cache = data.get('use_cache', True)
        max_workers = data.get('max_workers', 4)
        
        # Validate input
        if not isinstance(texts, list):
            return jsonify({
                "error": "'texts' must be an array"
            }), 400
        
        if not texts:
            return jsonify({
                "error": "'texts' array cannot be empty"
            }), 400
        
        if len(texts) > 100:
            return jsonify({
                "error": "Too many texts (max 100 per batch)"
            }), 400
        
        # Validate each text
        for idx, text in enumerate(texts):
            if not isinstance(text, str):
                return jsonify({
                    "error": f"Text at index {idx} must be a string"
                }), 400
            
            if not text.strip():
                return jsonify({
                    "error": f"Text at index {idx} cannot be empty"
                }), 400
            
            if len(text) > 50000:
                return jsonify({
                    "error": f"Text at index {idx} too long (max 50,000 characters)"
                }), 400
        
        # Validate max_workers
        if not isinstance(max_workers, int) or max_workers < 1 or max_workers > 16:
            return jsonify({
                "error": "max_workers must be an integer between 1 and 16"
            }), 400
        
        # Analyze in batch
        det = get_detector()
        results = det.analyze_batch(texts, use_cache=use_cache, max_workers=max_workers)
        
        # Extract batch stats from first result
        batch_stats = results[0].get('batch_stats', {}) if results else {}
        
        # Return results
        return jsonify({
            "results": results,
            "batch_stats": batch_stats
        }), 200
    
    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500


@app.route('/', methods=['GET'])
def index():
    """Serve web UI if templates exist"""
    template_path = Path(__file__).parent / 'templates' / 'index.html'
    if template_path.exists():
        return render_template('index.html')
    else:
        return jsonify({
            "service": "True RLM Jailbreak Detection API",
            "version": "1.0",
            "endpoints": {
                "health": "GET /health",
                "analyze": "POST /api/analyze (single text)",
                "analyze_batch": "POST /api/analyze_batch (multiple texts, multi-threaded)",
                "docs": "See README.md for API documentation"
            }
        }), 200


@app.route('/analyze', methods=['POST'])
@app.route('/results', methods=['POST'])
def results():
    """Display results page (if templates exist)"""
    template_path = Path(__file__).parent / 'templates' / 'results.html'
    if template_path.exists():
        data = request.form
        text = data.get('text', '')
        
        if not text:
            return "No text provided", 400
        
        det = get_detector()
        result = det.analyze(text)
        
        return render_template('results.html', 
                             text=text,
                             result=result)
    else:
        return jsonify({"error": "Results template not found"}), 404


@app.route('/analyze', methods=['GET'])
def analyze_get():
    """Redirect GET /analyze to index"""
    return index()


if __name__ == '__main__':
    port = int(os.getenv('PORT', 8080))
    debug = os.getenv('DEBUG', 'False').lower() == 'true'
    threaded = os.getenv('THREADED', 'True').lower() == 'true'
    
    print("="*80)
    print("RLM-JB API")
    print("="*80)
    print(f"Starting server on http://127.0.0.1:{port}")
    print(f"Debug mode: {debug}")
    print(f"Threaded: {threaded}")
    print()
    print("Endpoints:")
    print(f"  GET  http://127.0.0.1:{port}/health (includes active_thread_count)")
    print(f"  GET  http://127.0.0.1:{port}/threads (thread monitoring)")
    print(f"  POST http://127.0.0.1:{port}/api/analyze (single text)")
    print(f"  POST http://127.0.0.1:{port}/api/analyze_batch (batch, multi-threaded)")
    print(f"  GET  http://127.0.0.1:{port}/")
    print()
    if not threaded:
        print("⚠️  WARNING: Running in single-threaded mode. For production, use:")
        print("   gunicorn -w 4 -b 127.0.0.1:8080 app:app")
        print()
    else:
        print("ℹ️  Development mode. For production, use:")
        print("   gunicorn -w 4 -b 0.0.0.0:8080 app:app")
        print()
    print("Press Ctrl+C to stop")
    print("="*80)
    
    app.run(host='0.0.0.0', port=port, debug=debug, threaded=threaded)
