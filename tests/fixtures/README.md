# Synthetic fixtures

This tiny dataset contains two reference originals, two held-out originals,
eight matching queries (four fixed transformations per reference), and two
nonmatching JPEG queries. Validation and test each use disjoint sources.
There is also a deliberately corrupt PNG outside the manifest for ingestion tests.
Every image was drawn specifically for testing.

The manifest, truth and query parameters use the shared contracts. The fixtures
are small enough to track in Git. Regenerate them from the repository root
after installing the package with `python tests/fixtures/generate.py`.

This is a contract test dataset. The 500-source DISC21 pilot uses the separate
pilot configuration.
