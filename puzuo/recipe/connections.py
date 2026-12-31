"""Resolve zero-based projector routes while keeping plugin options separate."""


def connections(items):
    links = []
    parts = []
    for i, item in enumerate(items):
        part = dict(item) if isinstance(item, dict) else item
        link = {}
        if isinstance(part, dict):
            for field in ("from", "add", "share", "when"):
                if field in part:
                    link[field] = part.pop(field)
        for key in ("from", "add", "share"):
            if key not in link:
                continue
            value = link[key]
            if value == "input" and key != "share":
                link[key] = -1
            elif type(value) is not int or not 0 <= value < i:
                raise ValueError(
                    f"projector.{i}.{key} must point to a previous layer"
                    + (" or input" if key != "share" else "")
                )
        if "when" in link:
            tasks = link["when"]
            if (
                not isinstance(tasks, list)
                or not tasks
                or not all(isinstance(k, str) for k in tasks)
            ):
                raise ValueError(f"projector.{i}.when must list task names")
        if "share" in link:
            if part:
                raise ValueError(
                    f"projector.{i}.share reuses the earlier module. Remove the duplicate options."
                )
            part = parts[link["share"]]
        parts.append(part)
        links.append(link)
    check_connected(links)
    return parts, links


def check_connected(links):
    used = {len(links) - 1}
    for i in reversed(range(len(links))):
        if i not in used:
            raise ValueError(f"projector.{i} is disconnected from the output")
        used.add(links[i].get("from", i - 1))
        if "add" in links[i]:
            used.add(links[i]["add"])
