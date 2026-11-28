"""Offline speech: speech-to-text (faster-whisper) and text-to-speech (Piper).

Models are loaded from local folders only and never downloaded. Each model is
loaded once, on first use, and used by one request at a time.
"""
