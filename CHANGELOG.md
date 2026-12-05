# CHANGELOG

<!-- version list -->

## v0.4.3 (2026-12-05)

### Chores

- **lock**: Sync the project version with v0.4.2
  ([`7979980`](https://gitlab.com/squad-lab/qimchi-connect/-/commit/7979980fe7d1e013d0c3a844cdee0420383ca95b))


## v0.4.2 (2026-11-30)

### Bug Fixes

- **ci**: Publish only the current version's release notes
  ([`b532858`](https://gitlab.com/squad-lab/qimchi-connect/-/commit/b53285833bf5fd66feffd18dcf6871723e491fd5))

- **qanary**: Serve the last snapshot during store rewrites
  ([`c1f4bb9`](https://gitlab.com/squad-lab/qimchi-connect/-/commit/c1f4bb9b1b5b9ec79b58934d6ade2494a18ab95a))


## v0.4.1 (2026-11-18)

### Bug Fixes

- **ci**: Temporarily exclude Python 3.15 from pytest matrix until h5py support is available
  ([`43f4753`](https://gitlab.com/squad-lab/qimchi-connect/-/commit/43f4753f6a372c4fb7ac54140320a1f956c2d1ce))

- **lifecycle**: End registrations before removing providers
  ([`a3a5282`](https://gitlab.com/squad-lab/qimchi-connect/-/commit/a3a52824eba55b77d1505d94af406085183df488))

- **snapshot**: Send full snapshots when rows can change
  ([`f53088a`](https://gitlab.com/squad-lab/qimchi-connect/-/commit/f53088a3ebf18954b0fab3dca21d764d5d827197))

### Chores

- **lock**: Refresh project metadata
  ([`e0e0892`](https://gitlab.com/squad-lab/qimchi-connect/-/commit/e0e0892938f2d2e73e9d7a24e079317db844faf5))

### Continuous Integration

- Test Python 3.15
  ([`da1e0c1`](https://gitlab.com/squad-lab/qimchi-connect/-/commit/da1e0c1d2426a37890459f781a71bef8a5f079ec))

### Documentation

- Document the Qimchi-Connect protocol
  ([`c02640f`](https://gitlab.com/squad-lab/qimchi-connect/-/commit/c02640f9232254d83960cf5c422b9cfbe6957d87))


## v0.4.0 (2026-11-10)

### Continuous Integration

- Migrate Zenodo archiving to the records API
  ([`002b523`](https://gitlab.com/squad-lab/qimchi-connect/-/commit/002b523645545e1be3024f0c97511a7f9f47f2bd))

- Test Windows on Python 3.14
  ([`6e84e32`](https://gitlab.com/squad-lab/qimchi-connect/-/commit/6e84e329c289666360573be8a80e08b0ea3fd64b))

### Documentation

- Add the Zenodo DOI and Vincent Mourik to project metadata
  ([`8ab66b6`](https://gitlab.com/squad-lab/qimchi-connect/-/commit/8ab66b6bcd5d741bd0aa138439d35aa1275b6773))

- Rewrite comments and docstrings for clarity
  ([`6469803`](https://gitlab.com/squad-lab/qimchi-connect/-/commit/646980349be24d412bd2a26025e56c9e7f5ff468))

### Features

- **qanary**: Support dict-backed Zarr stores
  ([`1115c4d`](https://gitlab.com/squad-lab/qimchi-connect/-/commit/1115c4d1da78b9af758e4e98ec90eb4479292fc0))


## v0.3.2 (2026-10-21)

### Bug Fixes

- **metadata**: Publish citation and author metadata
  ([`88fdef9`](https://gitlab.com/squad-lab/qimchi-connect/-/commit/88fdef90d99be3f44cc43e6f1f04d2a2a96daba0))

### Chores

- **metadata**: Add citation and ownership information
  ([`0d7198c`](https://gitlab.com/squad-lab/qimchi-connect/-/commit/0d7198c87bd7f3b871ba18ab512d0717f63b7dc0))

### Continuous Integration

- Keep the Zenodo token on the Zenodo host
  ([`a62ccaf`](https://gitlab.com/squad-lab/qimchi-connect/-/commit/a62ccaf4c25d309a3d3089a063b818d04c4fcf79))

- Synchronize citations and archive releases on Zenodo
  ([`f6869c3`](https://gitlab.com/squad-lab/qimchi-connect/-/commit/f6869c352ccc6335b6efc8bcde4c1f4a6558ab06))

### Documentation

- Align project naming and contributor guidance
  ([`a28dab7`](https://gitlab.com/squad-lab/qimchi-connect/-/commit/a28dab758aa0e10f102bcc16d6e75ee912e710b6))


## v0.3.1 (2026-09-16)

### Bug Fixes

- **server**: Finish requests admitted before shutdown
  ([`2ab18a8`](https://gitlab.com/squad-lab/qimchi-connect/-/commit/2ab18a80dd1a9018632b5eb2ac327338035123ec))

### Continuous Integration

- Apply ruff fixes on the branch instead of failing
  ([`ec16bce`](https://gitlab.com/squad-lab/qimchi-connect/-/commit/ec16bce58ffd0c9e9bcfd9cae0f0c2206b1f7510))


## v0.3.0 (2026-09-07)

### Chores

- **lock**: Sync the release version
  ([`cacc6e1`](https://gitlab.com/squad-lab/qimchi-connect/-/commit/cacc6e1f06158c066337a0f3ed7c988f61abc313))

### Features

- Support incremental row snapshots
  ([`ed3a677`](https://gitlab.com/squad-lab/qimchi-connect/-/commit/ed3a677bbd7578a13f4a4e1813cecf72da71d89f))

### Performance Improvements

- **server**: Make snapshot cache TTL configurable
  ([`500203f`](https://gitlab.com/squad-lab/qimchi-connect/-/commit/500203f84b2e5e04ae1f70d5fcc81214c8bb8632))


## v0.2.0 (2026-09-06)

### Chores

- Attribute release commits to the Janitor identity
  ([`2b095d2`](https://gitlab.com/squad-lab/qimchi-connect/-/commit/2b095d2aaf25eaafdd3140978bad6f32e55f928b))

- Attribute the copyright to SQUAD Lab
  ([`22a7d6c`](https://gitlab.com/squad-lab/qimchi-connect/-/commit/22a7d6c899693bda2014012258ba5d8b16fd571b))

- **deps**: Require QCoDeS 0.59 for examples
  ([`23a20e6`](https://gitlab.com/squad-lab/qimchi-connect/-/commit/23a20e631c0bfd328265074a391c79585138c485))

### Continuous Integration

- Detect a no-op release by comparing tags
  ([`fdfd322`](https://gitlab.com/squad-lab/qimchi-connect/-/commit/fdfd32273a61f46bce54e5d7637c60e1e4d69884))

### Documentation

- Add a PyPI version badge
  ([`21fb710`](https://gitlab.com/squad-lab/qimchi-connect/-/commit/21fb710468a43720fd3b540445cdb41817ecbe2d))

- Fix status badges going blank after a release
  ([`142bfcc`](https://gitlab.com/squad-lab/qimchi-connect/-/commit/142bfcc88a5d58fac1c769937fd6708ab89b3f4b))

- Update installation instructions to reference the preview branch
  ([`1acf7a0`](https://gitlab.com/squad-lab/qimchi-connect/-/commit/1acf7a05ea107acb2075123e33861dab0644b07b))

### Features

- Align live publishing with Qanary
  ([`c45c70e`](https://gitlab.com/squad-lab/qimchi-connect/-/commit/c45c70efa5119fc60c3a33c2d3f3cd39b095d4dc))

### Testing

- Pin the polling cache to one build per cache lifetime
  ([`452cf21`](https://gitlab.com/squad-lab/qimchi-connect/-/commit/452cf21be651a2219aaa489e53a241b3b94d23f9))

### Breaking Changes

- QCUtilsSnapshotProvider is replaced by QanarySnapshotProvider, and the live registry moves from
  ~/.qcutils to QIMCHI_HOME or ~/.qimchi.


## v0.1.0 (2026-09-05)

- Initial Release
