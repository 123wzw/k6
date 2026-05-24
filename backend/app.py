import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import uuid
import threading
import base64
import io
from PIL import Image
import numpy as np

from trainer import NeRFTrainer

app = Flask(__name__, static_folder='../frontend', static_url_path='')
CORS(app)

UPLOAD_FOLDER = 'uploads'
CHECKPOINT_FOLDER = 'checkpoints'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(CHECKPOINT_FOLDER, exist_ok=True)

training_sessions = {}


@app.route('/')
def index():
    return send_from_directory('../frontend', 'index.html')


@app.route('/api/upload', methods=['POST'])
def upload_images():
    session_id = str(uuid.uuid4())
    session_folder = os.path.join(UPLOAD_FOLDER, session_id)
    os.makedirs(session_folder, exist_ok=True)
    
    files = request.files.getlist('images')
    if len(files) == 0:
        return jsonify({'error': 'No images uploaded'}), 400
    
    saved_count = 0
    for file in files:
        if file.filename and file.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            filepath = os.path.join(session_folder, file.filename)
            file.save(filepath)
            saved_count += 1
    
    if saved_count == 0:
        return jsonify({'error': 'No valid images uploaded'}), 400
    
    training_sessions[session_id] = {
        'status': 'ready',
        'folder': session_folder,
        'progress': 0,
        'loss': None,
        'checkpoint': None
    }
    
    return jsonify({
        'session_id': session_id,
        'images_uploaded': saved_count
    })


@app.route('/api/train/<session_id>', methods=['POST'])
def train(session_id):
    if session_id not in training_sessions:
        return jsonify({'error': 'Session not found'}), 404
    
    session = training_sessions[session_id]
    if session['status'] == 'training':
        return jsonify({'error': 'Training already in progress'}), 400
    
    num_epochs = request.json.get('epochs', 300)
    
    def progress_callback(epoch, total, progress, loss):
        session['progress'] = progress
        session['loss'] = float(loss)
        session['current_epoch'] = epoch
        session['total_epochs'] = total
    
    def train_thread():
        try:
            session['status'] = 'training'
            trainer = NeRFTrainer()
            
            losses = trainer.train(
                session['folder'],
                num_epochs=num_epochs,
                progress_callback=progress_callback
            )
            
            checkpoint_path = os.path.join(CHECKPOINT_FOLDER, f'{session_id}.pth')
            trainer.save_checkpoint(checkpoint_path)
            
            session['status'] = 'completed'
            session['checkpoint'] = checkpoint_path
            session['final_loss'] = float(np.mean(losses[-50:]))
            
        except Exception as e:
            session['status'] = 'error'
            session['error'] = str(e)
            print(f"Training error: {e}")
    
    threading.Thread(target=train_thread, daemon=True).start()
    
    return jsonify({'message': 'Training started'})


@app.route('/api/status/<session_id>', methods=['GET'])
def get_status(session_id):
    if session_id not in training_sessions:
        return jsonify({'error': 'Session not found'}), 404
    
    session = training_sessions[session_id]
    return jsonify({
        'status': session['status'],
        'progress': session.get('progress', 0),
        'loss': session.get('loss'),
        'current_epoch': session.get('current_epoch'),
        'total_epochs': session.get('total_epochs'),
        'checkpoint': session.get('checkpoint') is not None,
        'final_loss': session.get('final_loss')
    })


@app.route('/api/render/<session_id>', methods=['POST'])
def render_view(session_id):
    if session_id not in training_sessions:
        return jsonify({'error': 'Session not found'}), 404
    
    session = training_sessions[session_id]
    if session['status'] != 'completed' or not session.get('checkpoint'):
        return jsonify({'error': 'Model not trained yet'}), 400
    
    try:
        theta = request.json.get('theta', 0.0)
        phi = request.json.get('phi', 0.0)
        radius = request.json.get('radius', 4.0)
        
        material_params = {
            'ao_strength': request.json.get('ao_strength', 0.0),
            'metallic': request.json.get('metallic'),
            'roughness': request.json.get('roughness')
        }
        
        if session.get('trainer') is None:
            trainer = NeRFTrainer()
            trainer.load_checkpoint(session['checkpoint'])
            session['trainer'] = trainer
        else:
            trainer = session['trainer']
        
        c2w = np.eye(4, dtype=np.float32)
        c2w[0, 3] = radius * np.cos(theta) * np.cos(phi)
        c2w[1, 3] = radius * np.sin(phi)
        c2w[2, 3] = radius * np.sin(theta) * np.cos(phi)
        
        c2w[:3, :3] = np.array([
            [-np.sin(theta), np.cos(theta)*np.sin(phi), -np.cos(theta)*np.cos(phi)],
            [0, np.cos(phi), np.sin(phi)],
            [np.cos(theta), np.sin(theta)*np.sin(phi), -np.sin(theta)*np.cos(phi)]
        ], dtype=np.float32)
        
        import torch
        pose = torch.tensor(c2w)
        frame = trainer.render_view(pose, material_params=material_params)
        
        img = Image.fromarray(frame)
        buffer = io.BytesIO()
        img.save(buffer, format='PNG')
        img_str = base64.b64encode(buffer.getvalue()).decode()
        
        return jsonify({
            'image': f'data:image/png;base64,{img_str}'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/spiral/<session_id>', methods=['POST'])
def render_spiral(session_id):
    if session_id not in training_sessions:
        return jsonify({'error': 'Session not found'}), 404
    
    session = training_sessions[session_id]
    if session['status'] != 'completed' or not session.get('checkpoint'):
        return jsonify({'error': 'Model not trained yet'}), 400
    
    try:
        num_frames = request.json.get('frames', 12)
        
        material_params = {
            'ao_strength': request.json.get('ao_strength', 0.0),
            'metallic': request.json.get('metallic'),
            'roughness': request.json.get('roughness')
        }
        
        if session.get('trainer') is None:
            trainer = NeRFTrainer()
            trainer.load_checkpoint(session['checkpoint'])
            session['trainer'] = trainer
        else:
            trainer = session['trainer']
        
        frames = trainer.render_spiral_video(num_frames=num_frames, material_params=material_params)
        
        encoded_frames = []
        for frame in frames:
            img = Image.fromarray(frame)
            buffer = io.BytesIO()
            img.save(buffer, format='PNG')
            img_str = base64.b64encode(buffer.getvalue()).decode()
            encoded_frames.append(f'data:image/png;base64,{img_str}')
        
        return jsonify({
            'frames': encoded_frames
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/sessions', methods=['GET'])
def list_sessions():
    sessions_info = []
    for sid, session in training_sessions.items():
        sessions_info.append({
            'id': sid,
            'status': session['status'],
            'progress': session.get('progress', 0)
        })
    return jsonify({'sessions': sessions_info})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
