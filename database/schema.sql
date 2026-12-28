-- =====================================================================
-- Bloom Heat Number OCR & Furnace Entry Tracking - MySQL schema
-- Flow: PLC Trigger -> Camera Images -> OCR -> Heat DB Validation
--       -> Manual Review (if needed) -> Serial No. & Image Archive
--       -> Furnace/Gate Tracking -> Reports
-- Run:  mysql -u root -p < schema.sql
-- =====================================================================

CREATE DATABASE IF NOT EXISTS bloom_tracking
  CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE bloom_tracking;

-- ---------- Users (operators / reviewers / admins) --------------------
CREATE TABLE IF NOT EXISTS users (
  user_id      INT AUTO_INCREMENT PRIMARY KEY,
  username     VARCHAR(50)  NOT NULL UNIQUE,
  full_name    VARCHAR(100) NOT NULL,
  password_hash VARCHAR(255) NOT NULL,
  role         ENUM('ADMIN','SUPERVISOR','OPERATOR','REVIEWER') NOT NULL DEFAULT 'OPERATOR',
  is_active    TINYINT(1) NOT NULL DEFAULT 1,
  created_at   DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- ---------- Camera stations (2 stations x Front & Back = 4 cameras) ----
CREATE TABLE IF NOT EXISTS camera_stations (
  station_id   INT AUTO_INCREMENT PRIMARY KEY,
  station_name VARCHAR(50) NOT NULL UNIQUE,      -- 'Station-1', 'Station-2'
  lift_height_m DECIMAL(5,2) DEFAULT 10.00,
  roi_width_mm  INT DEFAULT 350,                 -- heat number area
  roi_height_mm INT DEFAULT 250
);

CREATE TABLE IF NOT EXISTS cameras (
  camera_id    INT AUTO_INCREMENT PRIMARY KEY,
  station_id   INT,                              -- set for lift cameras
  furnace_id   INT,                              -- set for furnace gate cameras
  camera_code  VARCHAR(20) NOT NULL UNIQUE,      -- 'CAM-1F', 'CAM-1R', 'CAM-G1' ...
  side         ENUM('FRONT','REAR','GATE') NOT NULL,
  resolution_mp TINYINT DEFAULT 8,
  ip_address   VARCHAR(45),
  stream_url   VARCHAR(255),                     -- live view URL for the main console
  status       ENUM('ONLINE','OFFLINE','FAULT') NOT NULL DEFAULT 'ONLINE',
  last_heartbeat DATETIME,
  FOREIGN KEY (station_id) REFERENCES camera_stations(station_id)
);

-- ---------- Furnaces & Gates -------------------------------------------
CREATE TABLE IF NOT EXISTS furnaces (
  furnace_id   INT AUTO_INCREMENT PRIMARY KEY,
  furnace_name VARCHAR(50) NOT NULL UNIQUE,      -- 'Furnace-1', 'Furnace-2'
  capacity_blooms INT DEFAULT 0,
  status       ENUM('AVAILABLE','BUSY','MAINTENANCE','OFFLINE') NOT NULL DEFAULT 'AVAILABLE',
  door_status  ENUM('OPEN','CLOSED') NOT NULL DEFAULT 'CLOSED'
);

CREATE TABLE IF NOT EXISTS furnace_gates (
  gate_id      INT AUTO_INCREMENT PRIMARY KEY,
  furnace_id   INT NOT NULL,
  gate_name    VARCHAR(10) NOT NULL,             -- 'Gate A', 'Gate B'
  permissive   TINYINT(1) NOT NULL DEFAULT 1,    -- PLC permissive to enter
  monitoring_camera TINYINT(1) NOT NULL DEFAULT 0, -- optional gate camera
  status       ENUM('OPEN','CLOSED','FAULT') NOT NULL DEFAULT 'CLOSED',
  UNIQUE KEY uq_furnace_gate (furnace_id, gate_name),
  FOREIGN KEY (furnace_id) REFERENCES furnaces(furnace_id)
);

-- ---------- Third-party heat master (cache of external DB / API) --------
CREATE TABLE IF NOT EXISTS heat_master (
  heat_number  VARCHAR(20) PRIMARY KEY,          -- e.g. 'H7236'
  steel_grade  VARCHAR(30),
  section_size VARCHAR(30),
  planned_blooms INT,
  source_system VARCHAR(50) DEFAULT 'THIRD_PARTY',
  synced_at    DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- ---------- PLC trigger events -----------------------------------------
CREATE TABLE IF NOT EXISTS plc_events (
  event_id     BIGINT AUTO_INCREMENT PRIMARY KEY,
  station_id   INT,
  event_type   ENUM('BLOOM_ARRIVED','LIFT_UP','LIFT_DOWN','CONVEYOR_START',
                    'CONVEYOR_STOP','DIVERTER','INTERLOCK','GATE_OPEN','GATE_CLOSE') NOT NULL,
  tag_value    VARCHAR(100),
  event_time   DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
  FOREIGN KEY (station_id) REFERENCES camera_stations(station_id),
  INDEX idx_plc_time (event_time)
);

-- ---------- Blooms (one row per physical bloom) ------------------------
CREATE TABLE IF NOT EXISTS blooms (
  bloom_id     BIGINT AUTO_INCREMENT PRIMARY KEY,
  serial_no    VARCHAR(20) UNIQUE,               -- 'S/N 000123', generated after validation
  sequence_no  INT NOT NULL,                     -- position on conveyor
  station_id   INT NOT NULL,
  plc_event_id BIGINT,
  length_mm    INT DEFAULT 6000,
  depth_mm     INT DEFAULT 350,
  final_heat_number VARCHAR(20),                 -- accepted heat number
  status       ENUM('DETECTED','OCR_DONE','VALIDATED','MISMATCH',
                    'IN_REVIEW','APPROVED','REJECTED','IN_FURNACE') NOT NULL DEFAULT 'DETECTED',
  detected_at  DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at   DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  FOREIGN KEY (station_id)   REFERENCES camera_stations(station_id),
  FOREIGN KEY (plc_event_id) REFERENCES plc_events(event_id),
  INDEX idx_bloom_heat (final_heat_number),
  INDEX idx_bloom_status (status)
);

-- ---------- Images captured per bloom (archive) ------------------------
CREATE TABLE IF NOT EXISTS bloom_images (
  image_id     BIGINT AUTO_INCREMENT PRIMARY KEY,
  bloom_id     BIGINT NOT NULL,
  camera_id    INT NOT NULL,
  image_path   VARCHAR(255) NOT NULL,
  quality_score DECIMAL(5,2),                    -- sharpness / exposure check
  quality_ok   TINYINT(1) NOT NULL DEFAULT 1,
  captured_at  DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
  FOREIGN KEY (bloom_id)  REFERENCES blooms(bloom_id),
  FOREIGN KEY (camera_id) REFERENCES cameras(camera_id)
);

-- ---------- OCR results (one per image) --------------------------------
CREATE TABLE IF NOT EXISTS ocr_results (
  ocr_id       BIGINT AUTO_INCREMENT PRIMARY KEY,
  bloom_id     BIGINT NOT NULL,
  image_id     BIGINT NOT NULL,
  read_text    VARCHAR(20),
  confidence   DECIMAL(5,2),                     -- 0-100 %
  engine       VARCHAR(30) DEFAULT 'chalk_ocr',
  processed_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
  FOREIGN KEY (bloom_id) REFERENCES blooms(bloom_id),
  FOREIGN KEY (image_id) REFERENCES bloom_images(image_id)
);

-- ---------- Heat number validation against third-party DB --------------
CREATE TABLE IF NOT EXISTS heat_validations (
  validation_id BIGINT AUTO_INCREMENT PRIMARY KEY,
  bloom_id     BIGINT NOT NULL,
  ocr_heat_number VARCHAR(20),
  result       ENUM('MATCH','MISMATCH','NOT_FOUND','LOW_CONFIDENCE') NOT NULL,
  best_confidence DECIMAL(5,2),
  checked_at   DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (bloom_id) REFERENCES blooms(bloom_id)
);

-- ---------- Manual review for mismatch / low confidence ----------------
CREATE TABLE IF NOT EXISTS manual_reviews (
  review_id    BIGINT AUTO_INCREMENT PRIMARY KEY,
  bloom_id     BIGINT NOT NULL,
  reason       ENUM('MISMATCH','LOW_CONFIDENCE','NOT_FOUND','IMAGE_QUALITY') NOT NULL,
  ocr_value    VARCHAR(20),
  corrected_value VARCHAR(20),
  decision     ENUM('PENDING','APPROVED','CORRECTED','REJECTED') NOT NULL DEFAULT 'PENDING',
  reviewer_id  INT,
  remarks      VARCHAR(255),
  created_at   DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  reviewed_at  DATETIME,
  FOREIGN KEY (bloom_id)    REFERENCES blooms(bloom_id),
  FOREIGN KEY (reviewer_id) REFERENCES users(user_id)
);

-- ---------- Furnace entries (UNIQUE bloom_id = duplicate prevention) ---
CREATE TABLE IF NOT EXISTS furnace_entries (
  entry_id     BIGINT AUTO_INCREMENT PRIMARY KEY,
  bloom_id     BIGINT NOT NULL UNIQUE,
  furnace_id   INT NOT NULL,
  gate_id      INT NOT NULL,
  heat_number  VARCHAR(20) NOT NULL,
  entry_time   DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  verified_by_gate_camera TINYINT(1) NOT NULL DEFAULT 0,
  gate_camera_id INT,                            -- camera that counted the entry
  FOREIGN KEY (gate_camera_id) REFERENCES cameras(camera_id),
  FOREIGN KEY (bloom_id)   REFERENCES blooms(bloom_id),
  FOREIGN KEY (furnace_id) REFERENCES furnaces(furnace_id),
  FOREIGN KEY (gate_id)    REFERENCES furnace_gates(gate_id),
  INDEX idx_entry_time (entry_time)
);

-- ---------- Alarms ------------------------------------------------------
CREATE TABLE IF NOT EXISTS alarms (
  alarm_id     BIGINT AUTO_INCREMENT PRIMARY KEY,
  alarm_type   ENUM('CAMERA_FAULT','PLC_COMM','OCR_LOW_CONF','HEAT_MISMATCH',
                    'DUPLICATE_ENTRY','GATE_FAULT','FURNACE_UNAVAILABLE','DB_INTERFACE') NOT NULL,
  severity     ENUM('INFO','WARNING','CRITICAL') NOT NULL DEFAULT 'WARNING',
  message      VARCHAR(255) NOT NULL,
  bloom_id     BIGINT,
  is_acknowledged TINYINT(1) NOT NULL DEFAULT 0,
  acknowledged_by INT,
  raised_at    DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  acknowledged_at DATETIME,
  FOREIGN KEY (bloom_id) REFERENCES blooms(bloom_id),
  FOREIGN KEY (acknowledged_by) REFERENCES users(user_id)
);

-- ---------- Audit log ---------------------------------------------------
CREATE TABLE IF NOT EXISTS audit_log (
  audit_id     BIGINT AUTO_INCREMENT PRIMARY KEY,
  user_id      INT,
  action       VARCHAR(50) NOT NULL,             -- 'REVIEW_APPROVE', 'ALARM_ACK' ...
  table_name   VARCHAR(50),
  record_id    BIGINT,
  old_value    TEXT,
  new_value    TEXT,
  logged_at    DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (user_id) REFERENCES users(user_id)
);

-- ---------- Dashboard views --------------------------------------------
CREATE OR REPLACE VIEW v_today_furnace_counts AS
SELECT f.furnace_name, g.gate_name, COUNT(e.entry_id) AS entries_today
FROM furnace_gates g
JOIN furnaces f ON f.furnace_id = g.furnace_id
LEFT JOIN furnace_entries e ON e.gate_id = g.gate_id AND DATE(e.entry_time) = CURDATE()
GROUP BY f.furnace_name, g.gate_name;

CREATE OR REPLACE VIEW v_pending_reviews AS
SELECT r.review_id, b.bloom_id, b.sequence_no, r.reason, r.ocr_value, r.created_at
FROM manual_reviews r JOIN blooms b ON b.bloom_id = r.bloom_id
WHERE r.decision = 'PENDING';

-- ---------- Seed data ---------------------------------------------------
INSERT IGNORE INTO users (username, full_name, password_hash, role) VALUES
 ('admin',    'System Admin', SHA2('admin123',256), 'ADMIN'),
 ('operator1','Operator One', SHA2('op123',256),    'OPERATOR'),
 ('reviewer1','Reviewer One', SHA2('rv123',256),    'REVIEWER');

INSERT IGNORE INTO camera_stations (station_id, station_name) VALUES
 (1,'Station-1'), (2,'Station-2');

INSERT IGNORE INTO furnaces (furnace_id, furnace_name, capacity_blooms, status) VALUES
 (1,'Furnace-1',40,'AVAILABLE'), (2,'Furnace-2',40,'AVAILABLE');

-- Lift-1 front/rear, Lift-2 front/rear, one gate-counting camera per furnace
INSERT IGNORE INTO cameras (station_id, furnace_id, camera_code, side, ip_address) VALUES
 (1, NULL,'CAM-1F','FRONT','192.168.1.11'), (1, NULL,'CAM-1R','REAR','192.168.1.12'),
 (2, NULL,'CAM-2F','FRONT','192.168.1.21'), (2, NULL,'CAM-2R','REAR','192.168.1.22'),
 (NULL, 1,'CAM-G1','GATE','192.168.1.31'),  (NULL, 2,'CAM-G2','GATE','192.168.1.32');

INSERT IGNORE INTO furnace_gates (furnace_id, gate_name, monitoring_camera) VALUES
 (1,'Gate A',1), (1,'Gate B',1), (2,'Gate A',1), (2,'Gate B',1);

INSERT IGNORE INTO heat_master (heat_number, steel_grade, section_size, planned_blooms) VALUES
 ('H7236','SAE1008','350x350',24),
 ('H7237','EN8',    '350x350',24),
 ('H7240','SAE1045','350x350',20);
