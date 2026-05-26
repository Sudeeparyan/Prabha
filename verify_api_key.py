#!/usr/bin/env python3
"""
Verify Google Gemini API key functionality
"""

import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


def verify_api_key():
    """Test if the Google Gemini API key is valid and working"""

    api_key = os.getenv("GOOGLE_API_KEY")
    model_name = os.getenv("MODEL_NAME", "gemini-2.5-flash")

    if not api_key:
        print("❌ ERROR: GOOGLE_API_KEY not found in .env file")
        return False

    print(f"API Key found: {api_key[:20]}...{api_key[-5:]}")
    print(f"Model: {model_name}")
    print("-" * 60)

    try:
        # Import Gemini client
        from google import genai

        # Configure the client with the API key
        client = genai.Client(api_key=api_key)

        print("✓ Gemini client initialized successfully")
        print("-" * 60)

        # Test with a simple API call
        print("Testing API call with a simple prompt...")
        response = client.models.generate_content(
            model=model_name, contents="Say 'API Key is valid!' if you can read this."
        )

        print(f"✓ API Response received:")
        print(f"  Status: Success")
        print(f"  Response: {response.text[:100]}...")
        print("-" * 60)
        print("✅ API Key is VALID and WORKING!")
        return True

    except ImportError as e:
        print(f"❌ ERROR: Failed to import google-genai library")
        print(f"   Please install it with: pip install google-genai")
        print(f"   Error: {str(e)}")
        return False

    except Exception as e:
        print(f"❌ ERROR: API key validation failed")
        print(f"   Error Type: {type(e).__name__}")
        print(f"   Error Message: {str(e)}")
        return False


if __name__ == "__main__":
    success = verify_api_key()
    exit(0 if success else 1)
