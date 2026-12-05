# pip install vllm==0.8.5 vllm[audio]

vllm serve ~/MyCode/whisper-vllm/whisper-large-v3 \
    --host 0.0.0.0 \
    --port 8000 \
    --no-enable-prefix-caching \
    --dtype float16

curl -s -X POST \
  -H "Content-Type: multipart/form-data" \
  -F "file=@./whisper_vllm_test.wav" \
  -F "model=/home/kermit/MyCode/whisper-vllm/whisper-large-v3" \
  http://localhost:8000/v1/audio/transcriptions

curl http://localhost:8000/v1/models