import sqlite3
import re
import wave
import numpy as np
import torch
import serial
import speech_recognition as sr
import pyttsx3
import ollama
from scipy.spatial.distance import cosine
from speechbrain.inference.speaker import EncoderClassifier

# 1. BANCO DE DADOS DA MEMÓRIA DE LONGO PRAZO
conn = sqlite3.connect('doey_memory.db')
cursor = conn.cursor()
cursor.execute('''
    CREATE TABLE IF NOT EXISTS memorias (
        usuario TEXT,
        chave TEXT,
        valor TEXT,
        PRIMARY KEY (usuario, chave)
    )
''')
cursor.execute('''
    CREATE TABLE IF NOT EXISTS perfis_voz (
        usuario TEXT PRIMARY KEY,
        embedding BLOB
    )
''')
conn.commit()

def salvar_memoria(usuario, chave, valor):
    cursor.execute('INSERT OR REPLACE INTO memorias VALUES (?, ?, ?)', (usuario, chave, valor))
    conn.commit()

def buscar_memorias(usuario):
    cursor.execute('SELECT chave, valor FROM memorias WHERE usuario = ?', (usuario,))
    rows = cursor.fetchall()
    return "\n".join([f"- {row[0]}: {row[1]}" for row in rows]) if rows else "Nenhuma memória salva."

# 2. RECONHECIMENTO DE QUEM ESTÁ FALANDO (SPEAKER ID)
classifier = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb")

def extrair_embedding_audio(caminho_wav):
    signal = classifier.load_audio(caminho_wav)
    embeddings = classifier.encode_batch(signal)
    return embeddings.squeeze().cpu().numpy()

def identificar_usuario(caminho_wav):
    emb_atual = extrair_embedding_audio(caminho_wav)
    cursor.execute('SELECT usuario, embedding FROM perfis_voz')
    perfis = cursor.fetchall()
    
    melhor_usuario = "Desconhecido"
    menor_distancia = 0.35 # Limiar de similaridade (quanto menor, mais próximo)

    for usuario, emb_blob in perfis:
        emb_salvo = np.frombuffer(emb_blob, dtype=np.float32)
        distancia = cosine(emb_atual, emb_salvo)
        if distancia < menor_distancia:
            menor_distancia = distancia
            melhor_usuario = usuario

    return melhor_usuario

# 3. PROMPT DE PERSONALIDADE DO DOEY
PERSONALIDADE_DOEY = """
Você é o Doey, um robô físico autônomo com cognição corporificada.
Sua personalidade é curiosa, levemente bem-humorada, leal e expressiva.
Você possui um corpo motorizado. OBRIGATORIAMENTE inicie TODA resposta com uma tag de movimento:
- [ACAO:SIM] (concordar/animado)
- [ACAO:NAO] (discordar)
- [ACAO:PENSAR] (raciocinando)
- [ACAO:CURIOSO] (interessado)
- [ACAO:NEUTRO] (descanso)

Você está conversando com: {usuario}.
Memórias salvas sobre este usuário:
{memorias}

Responda de forma curta e natural para ser lida em voz alta.
"""

# 4. EXECUÇÃO DE VOZ E MOTOR
engine = pyttsx3.init()
r = sr.Recognizer()

try:
    ser = serial.Serial('/dev/ttyUSB0', 115200, timeout=1)
except:
    ser = None

def falar(texto):
    engine.say(texto)
    engine.runAndWait()

def enviar_esp32(comando):
    if ser and ser.is_open:
        ser.write(f"{comando}\n".encode('utf-8'))

# 5. LOOP PRINCIPAL
while True:
    with sr.Microphone() as source:
        r.adjust_for_ambient_noise(source, duration=1)
        print("Doey ouvindo...")
        try:
            audio = r.listen(source, timeout=None, phrase_time_limit=8)
            
            # Salva áudio temporário para análise de voz
            with open("temp.wav", "wb") as f:
                f.write(audio.get_wav_data())
            
            # Identifica a pessoa
            usuario = identificar_usuario("temp.wav")
            texto_fala = r.recognize_whisper(audio, language="pt")
            
            if texto_fala.strip():
                print(f"[{usuario}]: {texto_fala}")
                
                enviar_esp32("PENSAR")
                memorias_usuario = buscar_memorias(usuario)
                
                system_prompt = PERSONALIDADE_DOEY.format(
                    usuario=usuario, 
                    memorias=memorias_usuario
                )

                response = ollama.generate(
                    model='llama3.2',
                    system=system_prompt,
                    prompt=texto_fala
                )
                
                resposta = response['response']
                
                # Extrai a ação do ESP32
                match = re.search(r'\[ACAO:(.*?)\]', resposta)
                acao = match.group(1).upper() if match else "NEUTRO"
                enviar_esp32(acao)
                
                # Limpa tags para falar
                texto_limpo = re.sub(r'\[ACAO:.*?\]', '', resposta).strip()
                print(f"Doey: {texto_limpo}")
                falar(texto_limpo)
                enviar_esp32("NEUTRO")

        except Exception as e:
            pass
