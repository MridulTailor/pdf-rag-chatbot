"""
Utility functions for the PDF RAG Chatbot
"""
from pathlib import Path
from typing import List, Optional
import hashlib
import json
from datetime import datetime


def calculate_file_hash(file_path: Path) -> str:
    """
    Calculate MD5 hash of a file for change detection.
    
    Args:
        file_path: Path to file
        
    Returns:
        MD5 hash string
    """
    hash_md5 = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def get_directory_hash(directory: Path, extension: str = ".pdf") -> str:
    """
    Calculate combined hash of all files in directory.
    Useful for detecting if re-indexing is needed.
    
    Args:
        directory: Directory to hash
        extension: File extension to include
        
    Returns:
        Combined hash string
    """
    file_hashes = []
    
    for file_path in sorted(directory.glob(f"*{extension}")):
        file_hash = calculate_file_hash(file_path)
        file_hashes.append(f"{file_path.name}:{file_hash}")
    
    combined = "|".join(file_hashes)
    return hashlib.md5(combined.encode()).hexdigest()


def format_file_size(size_bytes: int) -> str:
    """
    Format bytes into human-readable size.
    
    Args:
        size_bytes: Size in bytes
        
    Returns:
        Formatted string (e.g., "1.5 MB")
    """
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.1f} PB"


def truncate_text(text: str, max_length: int = 100, suffix: str = "...") -> str:
    """
    Truncate text to maximum length.
    
    Args:
        text: Text to truncate
        max_length: Maximum length
        suffix: Suffix to add if truncated
        
    Returns:
        Truncated text
    """
    if len(text) <= max_length:
        return text
    return text[:max_length - len(suffix)] + suffix


def save_json(data: dict, file_path: Path) -> bool:
    """
    Save data to JSON file safely.
    
    Args:
        data: Dictionary to save
        file_path: Path to save to
        
    Returns:
        True if successful, False otherwise
    """
    try:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        return True
    except Exception as e:
        print(f"Failed to save JSON: {e}")
        return False


def load_json(file_path: Path) -> Optional[dict]:
    """
    Load data from JSON file safely.
    
    Args:
        file_path: Path to load from
        
    Returns:
        Dictionary if successful, None otherwise
    """
    try:
        if not file_path.exists():
            return None
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"Failed to load JSON: {e}")
        return None


def get_timestamp() -> str:
    """Get current timestamp in ISO format"""
    return datetime.now().isoformat()


def format_timestamp(iso_timestamp: str) -> str:
    """
    Format ISO timestamp into readable format.
    
    Args:
        iso_timestamp: ISO format timestamp
        
    Returns:
        Formatted string
    """
    try:
        dt = datetime.fromisoformat(iso_timestamp)
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return iso_timestamp


class RateLimiter:
    """Simple rate limiter for API calls"""
    
    def __init__(self, max_calls: int, time_window: float):
        """
        Initialize rate limiter.
        
        Args:
            max_calls: Maximum number of calls allowed
            time_window: Time window in seconds
        """
        self.max_calls = max_calls
        self.time_window = time_window
        self.calls: List[float] = []
    
    def is_allowed(self) -> bool:
        """Check if a call is allowed under rate limit"""
        import time
        now = time.time()
        
        # Remove old calls outside the time window
        self.calls = [call_time for call_time in self.calls 
                     if now - call_time < self.time_window]
        
        if len(self.calls) < self.max_calls:
            self.calls.append(now)
            return True
        
        return False
    
    def time_until_allowed(self) -> float:
        """Get seconds until next call is allowed"""
        import time
        if not self.calls:
            return 0.0
        
        oldest_call = min(self.calls)
        time_passed = time.time() - oldest_call
        
        if time_passed >= self.time_window:
            return 0.0
        
        return self.time_window - time_passed


def validate_pdf(file_path: Path) -> bool:
    """
    Validate if file is a valid PDF.
    
    Args:
        file_path: Path to file
        
    Returns:
        True if valid PDF, False otherwise
    """
    if not file_path.exists():
        return False
    
    if file_path.suffix.lower() != '.pdf':
        return False
    
    # Check PDF magic bytes (%PDF)
    try:
        with open(file_path, 'rb') as f:
            header = f.read(4)
            return header == b'%PDF'
    except Exception:
        return False


def sanitize_filename(filename: str) -> str:
    """
    Sanitize filename by removing invalid characters.
    
    Args:
        filename: Original filename
        
    Returns:
        Sanitized filename
    """
    import re
    # Remove invalid characters
    sanitized = re.sub(r'[<>:"/\\|?*]', '_', filename)
    # Remove leading/trailing spaces and dots
    sanitized = sanitized.strip('. ')
    # Limit length
    if len(sanitized) > 255:
        name, ext = sanitized.rsplit('.', 1) if '.' in sanitized else (sanitized, '')
        sanitized = name[:255-len(ext)-1] + '.' + ext if ext else name[:255]
    
    return sanitized or 'unnamed'
