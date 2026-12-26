# Smooth Fades

A plugin for [Music Assistant](https://music-assistant.io) that fades the sound instead of cutting it.

> **Alpha.** The fades are measured in tests, but have been heard on few speakers so far. Fades through
> AirPlay and with Spotify are not tested yet.

| Fade | When you | What happens | Default |
|---|---|---|---|
| Skip | go to the next, the previous or another song | the two songs overlap | 3 s |
| Seek | move within a song | the two positions overlap | 0.5 s |
| Pause | pause | the music fades out | 1 s |
| Start | start or resume | the music fades in | 2 s |
| Volume up | turn up the volume | the volume rises in small steps | 0.3 s |

You set the length of each fade in the options of the plugin, and 0 turns a fade off. Turning the
volume down is immediate.

## What you need

- **Music Assistant 2.11** (2.11.0 to 2.11.2). On any other version the plugin shows an error and
  changes nothing: music plays as usual, without the fades, until a release of the plugin supports
  that version.
- **A player that plays through Sendspin.** Google Cast groups do not.
- **"Allow older Sendspin devices and apps" turned off** in the settings of the Sendspin provider.
  While it is on, which is the default, Music Assistant sends the whole queue as one stream and
  nothing can fade. Older Sendspin devices cannot connect while it is off.
- **Crossfade turned on** for the player, for the skip fade only.

A fade starts a moment after you press the button, because the player already holds some sound: 1 to
2 seconds for a skip, about half a second to a second for a pause or a seek. When a fade is not
possible, the song changes as it does without the plugin.

## How it works

Music Assistant has no hook for this. While the plugin is loaded, it replaces a few functions of the
built-in Sendspin provider in memory, and puts the originals back when it is turned off. It changes
no files and contacts no service.

| File | What it holds |
|---|---|
| `smooth_fades/__init__.py` | the plugin and its options |
| `smooth_fades/fades.py` | the fades themselves, the same for every version of Music Assistant |
| `smooth_fades/hooks.py` | what puts the fades in place and takes them away |
| `smooth_fades/versions/` | the playback loop of each supported Music Assistant, with the fades added |

The playback loop of Music Assistant is one long function, so a file in `versions/` holds a changed copy
of it (Apache-2.0), with little more than the calls to `fades.py` added. A checksum of the server's own
code decides which file fits, so one release of the plugin can support several versions of Music
Assistant, and a server it does not know is left alone.

## Development

```sh
uv sync
uv run pytest            # the files, and loading the plugin in a real server
scripts/server_tests.sh  # the fades, with the server's own Sendspin test helpers
scripts/run.sh           # a server with the plugin on http://localhost:8095
```

To support another version of Music Assistant:

1. `uv run python scripts/port.py <version>` merges what changed in the server into a copy for that
   version, or adds the version to a file that fits already. It marks what it cannot merge.
2. `uv run python scripts/server_pin.py <version>` moves the server that the tests use. Then run
   `uv sync` and all tests.

Keep the versions before it, so that you can update the plugin and the server in any order.

## Licence

Apache-2.0, like Music Assistant.
