# Twin Match

An offline teaching instrument for matching two views of synthetic specimens. Use Python 3.11 from the project root.

```sh
python3 -B -m twinmatch < sample_data/tie.jsonl
python3 -B -m twinmatch --archive saved.archive < sample_data/open.jsonl
python3 -B -m unittest discover -s tests -v
```

The terminal uses one JSON request and response per line. [Protocol](docs/PROTOCOL.md) describes the operators and [Model](docs/MODEL.md) defines the numerical observations.
