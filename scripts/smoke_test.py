"""One call per model: connectivity, reply format, log-probability support and cost per call.
Run this first. Cost: well under 1 cent per model."""
from _common import parser, setup
from swarm_lab.prompts import parse_reply, render_messages

if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    cfg, sess, _, _ = setup(args, "smoke")
    msgs = render_messages("What is the capital of Australia?")
    for name, cl in sess.clients.items():
        try:
            r = cl.generate(msgs, temperature=0.0, max_tokens=cfg["answers"]["max_tokens"], logprobs=True,
                            context={"qid": "smoke", "history": []}, tag="smoke")
            ans, conf = parse_reply(r.text)
            print(f"[{name}] OK  answer={ans!r} confidence={conf} tokens={r.usage} cost=${r.cost:.6f} "
                  f"logprobs={'yes' if r.logprobs else 'no'}")
            if r.logprobs:
                print(f"         first token alternatives: {r.logprobs[0][2][:5]}")
        except Exception as e:
            print(f"[{name}] FAILED: {type(e).__name__}: {e}")
    print(sess.summary())
