class Native:
    """Load locally and fuse compatible prompts into padded batches."""

    interface_version = 1

    def load(self, model, directory, spec, backend, options):
        model._load(directory, spec, backend)

    def predict(self, model, request, strategy, options):
        return model._predict(request, strategy)

    def batch(self, model, requests, batch_size, token_limit, options):
        return model._predict_batch(requests, batch_size, token_limit)


class Serial(Native):
    """Run one request at a time for a predictable peak batch size."""

    interface_version = 1

    def batch(self, model, requests, batch_size, token_limit, options):
        return [model.predict(request) for request in requests]


COMPONENTS = {"native": Native, "serial": Serial}
