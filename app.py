from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import sqlite3
from datetime import datetime

app = Flask(__name__)

model = joblib.load("model/room_price_model.pkl")

DATABASE = "bookings.db"


# Create database and bookings table
def init_db():
    conn = sqlite3.connect(DATABASE)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS bookings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            members INTEGER NOT NULL,
            room_size INTEGER NOT NULL,
            days INTEGER NOT NULL,
            room_type TEXT NOT NULL,
            predicted_price REAL NOT NULL,
            booking_date TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()


init_db()


def validate_booking(data):
    members = int(data["members"])
    room_size = int(data["room_size"])
    days = int(data["days"])
    room_type = data["room_type"]

    if not 1 <= members <= 6:
        raise ValueError("Members must be between 1 and 6")

    if not 100 <= room_size <= 600:
        raise ValueError("Room size must be 100-600 sq. ft.")

    if not 1 <= days <= 10:
        raise ValueError("Days must be between 1 and 10")

    if room_type not in ["Standard", "Deluxe", "Premium"]:
        raise ValueError("Invalid room type")

    return members, room_size, days, room_type


def predict_price(members, room_size, days, room_type):
    input_data = pd.DataFrame([{
        "members": members,
        "room_size": room_size,
        "days": days,
        "room_type": room_type
    }])

    return round(float(model.predict(input_data)[0]), 2)


@app.route("/")
def home():
    return render_template("index.html")


# API for price prediction
@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        members, room_size, days, room_type = validate_booking(data)
        price = predict_price(members, room_size, days, room_type)

        return jsonify({
            "success": True,
            "members": members,
            "room_size": room_size,
            "days": days,
            "room_type": room_type,
            "predicted_price": price,
            "currency": "INR"
        })

    except (ValueError, TypeError, KeyError) as e:
        return jsonify({"error": str(e)}), 400

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# API for saving a booking
@app.route("/api/book", methods=["POST"])
def book():
    try:
        data = request.get_json()

        members, room_size, days, room_type = validate_booking(data)

        # Calculate price again on the server
        price = predict_price(members, room_size, days, room_type)

        conn = sqlite3.connect(DATABASE)
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO bookings
            (members, room_size, days, room_type,
             predicted_price, booking_date)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            members,
            room_size,
            days,
            room_type,
            price,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))

        booking_id = cursor.lastrowid
        conn.commit()
        conn.close()

        return jsonify({
            "success": True,
            "message": "Booking saved successfully!",
            "booking_id": booking_id,
            "predicted_price": price
        })

    except (ValueError, TypeError, KeyError) as e:
        return jsonify({"error": str(e)}), 400

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# API to view all booking records
@app.route("/api/bookings", methods=["GET"])
def get_bookings():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row

    records = conn.execute(
        "SELECT * FROM bookings ORDER BY id DESC"
    ).fetchall()

    conn.close()

    return jsonify([dict(record) for record in records])


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)