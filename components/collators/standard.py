class Dynamic:
    """Pad each microbatch to its longest sequence, optionally packing shared material."""

    interface_version = 1

    def collate(self, rows, build, options):
        return build(rows)


COMPONENTS = {"dynamic": Dynamic}
