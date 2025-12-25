"""
File: db.py
Postgres helpers for vehicle rating storage.
Supports configuration via Environment Variables for security.
"""

import os
import psycopg2
import psycopg2.extras
import logging
from typing import Optional

logger = logging.getLogger(__name__)

def connect_to_db():
    """
    Connects to the Postgres database.
    Prioritizes Environment Variables, falls back to defaults.
    """
    # Production best practice: Load from env, default to provided strings if missing
    db_user = os.getenv("RRR_DB_USER", "rrrMaster")
    db_pass = os.getenv("RRR_DB_PASS", "rrrDB123!")
    db_host = os.getenv("RRR_DB_HOST", "rrrdb.cry4uoq4yc4j.us-east-2.rds.amazonaws.com")
    db_name = os.getenv("RRR_DB_NAME", "rrrdb")
    
    conn_params = {
        "user": db_user,
        "password": db_pass,
        "host": db_host,
        "port": 5432,
        "dbname": db_name,
        "sslmode": "require",
        "connect_timeout": 4, # Keep short for UI responsiveness
    }

    try:
        return psycopg2.connect(**conn_params)
    except Exception as e:
        logger.error(f"Database connection failed: {e}")
        return None

def get_vehicle_ratings(conn, plate: str) -> Optional[float]:
    """Fetch score for a license plate. Returns None if connection is broken or plate not found."""
    if conn is None:
        return None
        
    try:
        # Use DictCursor for readability
        with conn.cursor(cursor_factory=psycopg2.extras.DictCursor) as cur:
            cur.execute("SELECT score FROM vehicles WHERE license_plate = %s", (plate,))
            row = cur.fetchone()
            return float(row["score"]) if row else None
    except Exception as e:
        logger.error(f"Query failed for {plate}: {e}")
        conn.rollback()
        return None

def update_vehicle_score(conn, plate: str, score: float):
    """Upsert the vehicle score."""
    if conn is None:
        return

    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO vehicles(license_plate, score, rating_count)
                VALUES (%s, %s, 1)
                ON CONFLICT (license_plate)
                DO UPDATE SET
                  score = %s,
                  rating_count = vehicles.rating_count + 1
                """,
                (plate, score, score),
            )
        conn.commit()
    except Exception as e:
        logger.error(f"Update failed for {plate}: {e}")
        conn.rollback()

def insert_new_id(conn, plate: str):
    """Initialize a new vehicle with default score of 7.0."""
    if conn is None:
        return

    try:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO vehicles(license_plate, score, rating_count) VALUES (%s, %s, %s)",
                (plate, 7.0, 0),
            )
        conn.commit()
    except Exception as e:
        logger.error(f"Insert failed for {plate}: {e}")
        conn.rollback()

