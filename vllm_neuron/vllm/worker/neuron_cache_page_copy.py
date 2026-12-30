# SPDX-License-Identifier: Apache-2.0
"""Copy scheduler cache pages through one typed storage carrier."""

from __future__ import annotations

import torch

# Integer types with the width of each carrier element size, in bytes.
_INTEGER_TYPES = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def page_copy_rows(
    carrier: torch.Tensor,
    num_blocks: int,
    block_axis: int,
    byte_spans: tuple[tuple[int, int], ...] | None = None,
) -> torch.Tensor | None:
    """Return a contiguous carrier as a ``[rows, page]`` view for the page copy.

    Give this view to a ``NeuronCachePageCopy`` with ``row_input=True``. The
    compiled copy then indexes the rows of its input. Use this view on Neuron:
    a copy graph that reshapes a flat carrier input copies the full carrier at
    each call, and it holds a scratch buffer of the carrier size.

    Each span holds ``num_blocks`` pages, or ``2 * num_blocks`` K/V pages for
    block axis 1. The row view needs one page size for all spans, and each
    span must start at a page boundary.

    Args:
        carrier: Contiguous typed base of one cache allocation.
        num_blocks: Number of cache blocks in each span.
        block_axis: 0 for blocks first, 1 for a ``(2, num_blocks, ...)`` K/V span.
        byte_spans: ``(offset, length)`` byte spans of the carrier, or None for
            the whole carrier.

    Returns:
        The ``[rows, page]`` view, or None if the spans do not fit one page size.
        ``page_copy_rows_problem`` gives the reason for None.

    Example:
        >>> carrier = torch.zeros(4 * 8, dtype=torch.bfloat16)
        >>> page_copy_rows(carrier, 4, 0).shape
        torch.Size([4, 8])
    """
    if page_copy_rows_problem(carrier, num_blocks, block_axis, byte_spans):
        return None
    total = carrier.numel() * carrier.element_size()
    spans = byte_spans or ((0, total),)
    page = spans[0][1] // (num_blocks * (2 if block_axis == 1 else 1))
    return carrier.view(total // page, page // carrier.element_size())


def page_copy_rows_problem(
    carrier: torch.Tensor,
    num_blocks: int,
    block_axis: int,
    byte_spans: tuple[tuple[int, int], ...] | None = None,
) -> str | None:
    """Return the reason that a carrier has no ``[rows, page]`` page-copy view.

    The arguments are the same as for ``page_copy_rows``. Use the reason in
    a log message: the copy graph then reads the flat carrier, which is
    slower.

    Args:
        carrier: Contiguous typed base of one cache allocation.
        num_blocks: Number of cache blocks in each span.
        block_axis: 0 for blocks first, 1 for a ``(2, num_blocks, ...)`` K/V span.
        byte_spans: ``(offset, length)`` byte spans of the carrier, or None for
            the whole carrier.

    Returns:
        The reason as a clause that completes "because ...", or None when the
        view exists.

    Example:
        >>> carrier = torch.zeros(64, dtype=torch.float32)[::2]
        >>> page_copy_rows_problem(carrier, 4, 0)
        'the carrier is not contiguous'
    """
    if not carrier.is_contiguous():
        return "the carrier is not contiguous"
    if num_blocks <= 0:
        return "the carrier has no cache blocks"
    element = carrier.element_size()
    total = carrier.numel() * element
    spans = byte_spans or ((0, total),)
    pages_per_span = num_blocks * (2 if block_axis == 1 else 1)
    page_sizes = {length // pages_per_span for _, length in spans}
    if len(page_sizes) != 1:
        return "the layer spans of the carrier have different page sizes"
    (page,) = page_sizes
    if page <= 0 or any(length % pages_per_span for _, length in spans):
        return "a layer span of the carrier does not hold whole pages"
    if page % element:
        return (
            f"the {page}-byte page is not a multiple of the {element}-byte "
            "carrier element"
        )
    if total % page:
        return f"the {total}-byte carrier is not a multiple of the {page}-byte page"
    if any(offset % page for offset, _ in spans):
        return "a layer span of the carrier does not start at a page boundary"
    return None


class NeuronCachePageCopy(torch.nn.Module):
    """Apply page copies without separate mixed-dtype state inputs.

    The copy moves whole pages, so it works for a carrier of any dtype.

    Args:
        num_blocks: Number of cache blocks in the carrier.
        block_axis: Block axis of a page view: 0 for a recurrent carrier or
            a key-only attention carrier, 1 for an attention
            ``(2, num_blocks, ...)`` K/V carrier.
        byte_spans: ``(offset, length)`` byte spans of the carrier to copy, or
            None for the whole carrier.
        integer_copy: Copy through a same-width integer view of the carrier.
            CPU ``index_copy`` does not support every dtype, such as FP8.
            Native copies keep the carrier dtype to avoid a bitcast at the
            mutable output.
        row_input: The input is the ``[rows, page]`` view from
            ``page_copy_rows``. The copy then indexes rows and does not reshape
            its input. Without it, the input is the flat carrier.
    """

    def __init__(
        self,
        num_blocks: int,
        block_axis: int,
        byte_spans: tuple[tuple[int, int], ...] | None = None,
        integer_copy: bool = True,
        row_input: bool = False,
    ) -> None:
        super().__init__()
        self.num_blocks = num_blocks
        self.block_axis = block_axis
        self.byte_spans = byte_spans
        self.integer_copy = integer_copy
        self.row_input = row_input

    def forward(
        self,
        carrier: torch.Tensor,
        source_ids: torch.Tensor,
        destination_ids: torch.Tensor,
        zero_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Zero new pages, then copy all source pages before any destination write.

        Args:
            carrier: Contiguous typed base of one cache allocation.
            source_ids: Int64 source block IDs. Zero entries are padding.
            destination_ids: Int64 destination block IDs. A padding entry has
                0 here and in ``source_ids``.
            zero_ids: Int64 block IDs to clear. Zero entries are padding.

        Returns:
            The mutated storage carrier.

        Example:
            >>> copy = NeuronCachePageCopy(4, 0)
            >>> copy(carrier, source_ids, destination_ids, zero_ids)
        """
        copy_carrier = carrier
        if self.integer_copy:
            integer_type = _INTEGER_TYPES.get(carrier.element_size())
            if integer_type is None:
                raise ValueError(
                    f"The cache carrier dtype {carrier.dtype} has no integer view."
                )
            copy_carrier = carrier.view(integer_type)
        if self.row_input:
            self._copy_rows(copy_carrier, source_ids, destination_ids, zero_ids)
            return carrier
        flat = copy_carrier.view(-1)
        spans = self.byte_spans or ((0, carrier.numel() * carrier.element_size()),)
        pages_by_span = [
            flat.narrow(
                0,
                offset // copy_carrier.element_size(),
                length // copy_carrier.element_size(),
            ).view(
                (self.num_blocks, -1)
                if self.block_axis == 0
                else (2, self.num_blocks, -1)
            )
            for offset, length in spans
        ]
        # Keep one input-backed null-page write in the zero scatter. This avoids
        # a constant-only native scatter. Scheduler IDs exclude page 0.
        identity_ids = torch.zeros((1,), dtype=torch.int64, device=carrier.device)
        zero_destinations = torch.cat((identity_ids, zero_ids))
        zero_valid = torch.cat(
            (
                torch.zeros((1,), dtype=torch.bool, device=carrier.device),
                zero_ids != 0,
            )
        )
        # Valid zero IDs get exact zeros. Only the null page passes through
        # this select, and no layer reads the null page.
        for pages in pages_by_span:
            original_pages = torch.index_select(
                pages, self.block_axis, zero_destinations
            )
            valid_shape = (
                (zero_valid.shape[0], 1)
                if self.block_axis == 0
                else (1, zero_valid.shape[0], 1)
            )
            zero_pages = torch.where(
                zero_valid.reshape(valid_shape),
                torch.zeros_like(original_pages),
                original_pages,
            )
            pages.index_copy_(self.block_axis, zero_destinations, zero_pages)

        # Read all sources before the first destination write. A padded entry
        # has source and destination 0, so it copies the reserved null page to
        # itself. The copy only moves pages and never selects values, so every
        # copied byte stays bit-exact on any device.
        source_pages_by_span = [
            torch.index_select(pages, self.block_axis, source_ids)
            for pages in pages_by_span
        ]
        for pages, source_pages in zip(pages_by_span, source_pages_by_span):
            pages.index_copy_(self.block_axis, destination_ids, source_pages)
        return carrier

    def _copy_rows(
        self,
        rows: torch.Tensor,
        source_ids: torch.Tensor,
        destination_ids: torch.Tensor,
        zero_ids: torch.Tensor,
    ) -> None:
        """Zero and copy the pages of a ``[rows, page]`` carrier view in place.

        Block ``b`` of a span is the row ``base + b``. A K/V span has a K base
        and a V base. All spans and both halves share one select and one
        index copy for each step. The bases are row offsets in the index
        tensors, so the graph has no static offset into the carrier.
        """
        if rows.dim() != 2:
            raise ValueError("The row input of the page copy must be two-dimensional.")
        page_bytes = rows.shape[1] * rows.element_size()
        spans = self.byte_spans or ((0, rows.numel() * rows.element_size()),)
        bases = []
        for offset, _length in spans:
            base = offset // page_bytes
            bases.append(base)
            if self.block_axis == 1:
                bases.append(base + self.num_blocks)

        def rows_of(block_ids: torch.Tensor) -> torch.Tensor:
            if bases == [0]:
                return block_ids
            return torch.cat([block_ids + base for base in bases])

        # Keep one input-backed null-page write in the zero scatter. This avoids
        # a constant-only native scatter. Scheduler IDs exclude page 0.
        identity_ids = torch.zeros((1,), dtype=torch.int64, device=rows.device)
        zero_destinations = rows_of(torch.cat((identity_ids, zero_ids)))
        zero_valid = torch.cat(
            (
                torch.zeros((1,), dtype=torch.bool, device=rows.device),
                zero_ids != 0,
            )
        ).repeat(len(bases))
        # Valid zero IDs get exact zeros. Only the null page of each base passes
        # through this select, and no layer reads a null page.
        original_pages = torch.index_select(rows, 0, zero_destinations)
        zero_pages = torch.where(
            zero_valid.reshape(-1, 1),
            torch.zeros_like(original_pages),
            original_pages,
        )
        rows.index_copy_(0, zero_destinations, zero_pages)
        # Read all sources before the first destination write. A padded entry
        # copies the null page of its base to itself.
        source_pages = torch.index_select(rows, 0, rows_of(source_ids))
        rows.index_copy_(0, rows_of(destination_ids), source_pages)


def cache_storage_key(tensor: torch.Tensor) -> int:
    """Return a number that identifies the storage allocation of a cache tensor.

    In CPU compile mode the cache is on the meta device. A meta storage has no
    memory, so its ``data_ptr()`` is 0 and does not identify it. Use the
    identity of the storage object there. All views of one storage share it.

    Args:
        tensor: A cache tensor or a view of one.

    Returns:
        The storage address, or the storage identity on the meta device. Keys
        are valid only while the storage exists.

    Example:
        >>> a, b = (torch.empty(8, device="meta") for _ in range(2))
        >>> cache_storage_key(a) == cache_storage_key(b)
        False
        >>> cache_storage_key(a) == cache_storage_key(a[4:])
        True
    """
    storage = tensor.untyped_storage()
    return storage._cdata if storage.device.type == "meta" else storage.data_ptr()


def attention_cache_carrier(cache: torch.Tensor) -> torch.Tensor:
    """Return the existing contiguous typed base of an attention cache view.

    Args:
        cache: K or V view of an attention cache allocation.

    Returns:
        The original typed storage carrier.

    Raises:
        ValueError: If the cache has no contiguous typed base.

    Example:
        >>> carrier = attention_cache_carrier(k_cache)
    """
    base = cache
    while base._base is not None and base._base.dtype == cache.dtype:
        base = base._base
    if not base.is_contiguous():
        raise ValueError("The attention cache copy requires a contiguous typed base.")
    return base
