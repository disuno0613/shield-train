def test_sentencepiece_model_proto_loads_with_the_locked_protobuf():
    # transformers needs this module to load tokenizers that ship only a SentencePiece file (mDeBERTa, MiniLM).
    from sentencepiece import sentencepiece_model_pb2

    assert sentencepiece_model_pb2.ModelProto()
