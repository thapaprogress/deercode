import mysql.connector
import sys

db_config = {
    'host': 'localhost',
    'user': 'root',
    'password': '',
}

def create_db():
    try:
        conn = mysql.connector.connect(**db_config)
        cursor = conn.cursor()
        
        # Create database
        cursor.execute("CREATE DATABASE IF NOT EXISTS deer_identification_db")
        cursor.execute("USE deer_identification_db")
        
        # Create individuals table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS individuals (
                id INT AUTO_INCREMENT PRIMARY KEY,
                name VARCHAR(255) UNIQUE,
                is_trained BOOLEAN DEFAULT FALSE
            )
        """)
        
        # Create videos table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS videos (
                video_name VARCHAR(255) PRIMARY KEY,
                created_at DATETIME
            )
        """)
        
        # Create images table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS images (
                id INT AUTO_INCREMENT PRIMARY KEY,
                individual_id INT,
                file_path VARCHAR(512),
                part_type VARCHAR(50),
                source_video VARCHAR(255),
                frame_number INT,
                is_augmented BOOLEAN DEFAULT FALSE,
                is_representative BOOLEAN DEFAULT FALSE,
                FOREIGN KEY (individual_id) REFERENCES individuals(id),
                FOREIGN KEY (source_video) REFERENCES videos(video_name)
            )
        """)
        
        # Create features table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS features (
                image_id INT PRIMARY KEY,
                feature_vector BLOB,
                model_version INT,
                FOREIGN KEY (image_id) REFERENCES images(id)
            )
        """)
        
        print("✅ Database and tables created successfully.")
        
        conn.commit()
        cursor.close()
        conn.close()
    except Exception as e:
        print(f"❌ Error creating database: {e}")
        sys.exit(1)

if __name__ == "__main__":
    create_db()
