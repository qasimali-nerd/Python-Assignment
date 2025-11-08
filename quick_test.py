"""
Quick test runner to verify unit tests work with our new implementation.
"""

import subprocess
import sys
import os
from pathlib import Path


def run_unit_tests():
    """Run unit tests only (no integration tests that need servers)."""
    project_root = Path(__file__).parent
    os.chdir(project_root)
    
    print("🧪 Running Unit Tests for New Implementation")
    print("=" * 50)
    
    try:
        # Run unit tests only
        result = subprocess.run([
            sys.executable, "-m", "pytest", 
            "tests/unit/", 
            "-v", 
            "--tb=short",
            "-x"  # Stop on first failure
        ], capture_output=True, text=True, timeout=60)
        
        print("STDOUT:")
        print(result.stdout)
        
        if result.stderr:
            print("STDERR:")
            print(result.stderr)
        
        if result.returncode == 0:
            print("\n✅ Unit tests passed!")
            return True
        else:
            print(f"\n❌ Unit tests failed (exit code: {result.returncode})")
            return False
            
    except subprocess.TimeoutExpired:
        print("\n⏰ Tests timed out")
        return False
    except Exception as e:
        print(f"\n🚨 Error running tests: {e}")
        return False


if __name__ == "__main__":
    success = run_unit_tests()
    if not success:
        print("\n💡 Note: Some test failures are expected if dependencies are not installed")
        print("Run: python install_deps.py")
    sys.exit(0 if success else 1)