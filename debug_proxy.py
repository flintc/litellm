#!/usr/bin/env python3
"""
Simple debug proxy server that logs all incoming requests.
Run: python debug_proxy.py
Then point Claude Code to http://localhost:5005
"""

from http.server import HTTPServer, BaseHTTPRequestHandler
import json
import sys

LOG_FILE = "/tmp/debug_proxy.log"

def log(msg):
    with open(LOG_FILE, "a") as f:
        f.write(msg + "\n")
    print(msg, flush=True)

class DebugHandler(BaseHTTPRequestHandler):
    def log_request_details(self):
        log("\n" + "="*60)
        log(f"REQUEST: {self.command} {self.path}")
        log("="*60)
        
        log("\n--- HEADERS ---")
        for header, value in self.headers.items():
            # Mask tokens/keys for security but show they exist
            if 'key' in header.lower() or 'auth' in header.lower() or 'token' in header.lower():
                if len(value) > 20:
                    log(f"  {header}: {value[:10]}...{value[-10:]} (len={len(value)})")
                else:
                    log(f"  {header}: {value}")
            else:
                log(f"  {header}: {value}")
        
        # Read body if present
        content_length = self.headers.get('Content-Length')
        if content_length:
            body = self.rfile.read(int(content_length))
            log("\n--- BODY ---")
            try:
                parsed = json.loads(body)
                log(json.dumps(parsed, indent=2)[:2000])  # Limit output
                if len(body) > 2000:
                    log(f"... (truncated, total {len(body)} bytes)")
            except:
                log(body.decode('utf-8', errors='replace')[:2000])
        
        log("\n" + "="*60 + "\n")

    def do_GET(self):
        self.log_request_details()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(b'{"status": "logged"}')

    def do_POST(self):
        self.log_request_details()
        # Return a mock Anthropic response
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        response = {
            "id": "msg_debug",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "Debug proxy received your request!"}],
            "model": "claude-3-sonnet-20240229",
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "output_tokens": 10}
        }
        self.wfile.write(json.dumps(response).encode())

    def do_PUT(self):
        self.log_request_details()
        self.send_response(200)
        self.end_headers()

    def do_DELETE(self):
        self.log_request_details()
        self.send_response(200)
        self.end_headers()

if __name__ == '__main__':
    # Clear log file
    open(LOG_FILE, "w").close()
    
    port = 5005
    server = HTTPServer(('0.0.0.0', port), DebugHandler)
    log(f"Debug proxy server running on http://localhost:{port}")
    log(f"Logs written to: {LOG_FILE}")
    log("Point Claude Code to this URL to see what it sends")
    log("Press Ctrl+C to stop\n")
    server.serve_forever()
