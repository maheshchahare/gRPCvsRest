from concurrent import futures

import grpc

import multiply_pb2
import multiply_pb2_grpc


SERVER_WORKERS = 100
DEFAULT_RESPONSE_KB = 2
MAX_RESPONSE_KB = 500
RESPONSE_CHUNKS = 10


def parse_response_kb(message):
    response_kb = DEFAULT_RESPONSE_KB

    if ":" in message:
        try:
            _payload, response_meta = message.rsplit(":", 1)
            response_kb = int(response_meta)
        except ValueError:
            response_kb = DEFAULT_RESPONSE_KB

    return min(max(response_kb, 1), MAX_RESPONSE_KB)


def response_payload_chunks(response_kb):
    total_bytes = response_kb * 1024
    base_chunk_size = total_bytes // RESPONSE_CHUNKS
    remainder = total_bytes % RESPONSE_CHUNKS

    for index in range(RESPONSE_CHUNKS):
        chunk_size = base_chunk_size + (1 if index < remainder else 0)
        yield "y" * chunk_size


class ChatBotService(multiply_pb2_grpc.ChatBotServicer):
    def Chat(self, request, context):
        response_kb = parse_response_kb(request.message.strip())

        for chunk in response_payload_chunks(response_kb):
            yield multiply_pb2.ChatResponse(reply=chunk)


def serve():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=SERVER_WORKERS))
    multiply_pb2_grpc.add_ChatBotServicer_to_server(ChatBotService(), server)
    server.add_insecure_port("[::]:50051")
    server.start()
    print(f"Stress-ready gRPC server running on port 50051, workers={SERVER_WORKERS}")
    server.wait_for_termination()


if __name__ == "__main__":
    serve()
