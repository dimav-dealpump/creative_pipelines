# creative-pipeline

A pipeline for generating creative video content with voiceovers and captions.

## Setup

### Prerequisites

- Python 3.11+
- [Poetry](https://python-poetry.org/docs/#installation)
- ffmpeg installed on your system

### Installation

```bash
make install
cp .env.example .env
# Fill in your API keys in .env
```

## Usage

TODO: describe how to run the pipeline

## Architecture

TODO: describe the module structure and data flow

## Modules

- `src/ffmpeg/` — TODO: ffmpeg wrapper utilities
- `src/voiceover/` — TODO: ElevenLabs voiceover generation
- `src/captions/` — TODO: caption/subtitle generation
- `src/assets/` — TODO: asset management
- `src/pipeline/` — TODO: pipeline orchestration
- `src/ui/` — TODO: user interface

## Development

```bash
make test    # run tests
make lint    # run linter
make clean   # clean build artifacts
```

## License

TODO
