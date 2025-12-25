"""
File: main.py
Entry point for RoadRageRep on Raspberry Pi 4B.
Handles application bootstrapping and graceful exits.
"""

import sys
import logging
from db import connect_to_db
import touchscreenUI

# Configure basic logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(module)s: %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)

def main():
    logger.info("Starting RoadRageRep application...")
    
    # Attempt DB connection
    conn = connect_to_db()
    if not conn:
        logger.warning("DB connection unavailable. UI will run in offline mode (no rating saves).")
    else:
        logger.info("Database connected successfully.")

    logger.info("Launching Touchscreen UI...")
    
    try:
        touchscreenUI.launch_ui(conn)
    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
    except Exception as e:
        logger.exception(f"Fatal error in main loop: {e}")
    finally:
        if conn:
            conn.close()
            logger.info("Database connection closed.")
        logger.info("Application exited.")

if __name__ == "__main__":
    main()

