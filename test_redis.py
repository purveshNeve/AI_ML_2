
import redis

r = redis.Redis(
    host="localhost",
    port=6379,
    decode_responses=False
)

print("Redis connected:", r.ping())

keys = list(r.scan_iter(match="chunk:*"))

print("\nTotal stored chunks:", len(keys))

for key in keys:

    data = r.hgetall(key)

    print("\nKey:", key.decode())
    print("Source:", data[b"source"].decode())
    print("Text:", data[b"content"].decode())
    print("Embedding dimensions:", len(data[b"embedding"]) // 4)
