"""
Test runner for the Document QA Chatbot.
Runs all tests with proper configuration and reporting.
"""

import subprocess
import sys
import os
from pathlib import Path


def run_tests():
    """Run all tests with pytest."""
    project_root = Path(__file__).parent
    os.chdir(project_root)
    
    print("🧪 Running Document QA Chatbot Tests")
    print("=" * 50)
    
    # Test commands
    test_commands = [
        {
            "name": "Unit Tests",
            "cmd": [sys.executable, "-m", "pytest", "tests/unit", "-v", "--tb=short"],
            "description": "Testing individual components"
        },
        {
            "name": "Integration Tests", 
            "cmd": [sys.executable, "-m", "pytest", "tests/integration", "-v", "--tb=short"],
            "description": "Testing end-to-end functionality (requires running servers)"
        },
        {
            "name": "All Tests with Coverage",
            "cmd": [
                sys.executable, "-m", "pytest", 
                "tests/", 
                "-v", 
                "--tb=short",
                "--cov=backend",
                "--cov-report=html",
                "--cov-report=term-missing"
            ],
            "description": "Running all tests with coverage analysis"
        }
    ]
    
    results = {}
    
    for test_suite in test_commands:
        print(f"\n📋 {test_suite['name']}")
        print(f"   {test_suite['description']}")
        print("-" * 30)
        
        try:
            result = subprocess.run(
                test_suite["cmd"],
                capture_output=True,
                text=True,
                timeout=120  # 2 minute timeout
            )
            
            results[test_suite["name"]] = {
                "success": result.returncode == 0,
                "output": result.stdout,
                "error": result.stderr
            }
            
            if result.returncode == 0:
                print("✅ PASSED")
                if "coverage" in test_suite["name"].lower():
                    print("📊 Coverage report generated in htmlcov/")
            else:
                print("❌ FAILED")
                print("Error output:")
                print(result.stderr)
                
        except subprocess.TimeoutExpired:
            print("⏰ TIMEOUT - Tests took too long")
            results[test_suite["name"]] = {
                "success": False,
                "output": "",
                "error": "Test timeout"
            }
        except Exception as e:
            print(f"🚨 ERROR - {str(e)}")
            results[test_suite["name"]] = {
                "success": False,
                "output": "",
                "error": str(e)
            }
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 TEST SUMMARY")
    print("=" * 50)
    
    for name, result in results.items():
        status = "✅ PASSED" if result["success"] else "❌ FAILED"
        print(f"{name}: {status}")
        
        if not result["success"] and result["error"]:
            print(f"   Error: {result['error'][:100]}...")
    
    # Overall result
    all_passed = all(result["success"] for result in results.values())
    
    if all_passed:
        print("\n🎉 All tests passed!")
        return 0
    else:
        print("\n⚠️  Some tests failed. Check the output above.")
        return 1


if __name__ == "__main__":
    exit_code = run_tests()
    sys.exit(exit_code)