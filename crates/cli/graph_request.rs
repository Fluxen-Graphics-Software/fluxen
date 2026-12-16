//! Loads the graph selected by the CLI's existing headless argument parser.

use std::{
    fmt, fs,
    io::{self, Read},
};

use crate::{
    filtergraph::{self, Syntax},
    graph_args::GraphOptions,
    graph_document::GraphDocument,
};

#[derive(Debug)]
pub(crate) struct GraphRequestError(String);

impl fmt::Display for GraphRequestError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

impl std::error::Error for GraphRequestError {}

/// Loads an inline, file-backed, or standard-input graph with the invocation's bindings and maps.
pub(crate) fn load_document(options: &GraphOptions) -> Result<GraphDocument, GraphRequestError> {
    let requested_syntax = options
        .filter_syntax
        .as_deref()
        .map(Syntax::parse)
        .transpose()
        .map_err(|error| GraphRequestError(error.to_string()))?;
    if let Some(path) = &options.filter_complex_file {
        let source = if path == "-" {
            let mut source = String::new();
            io::stdin()
                .lock()
                .read_to_string(&mut source)
                .map_err(|error| {
                    GraphRequestError(format!("failed to read graph document: {error}"))
                })?;
            source
        } else {
            fs::read_to_string(path).map_err(|error| {
                GraphRequestError(format!(
                    "failed to read graph document {}: {error}",
                    path.display()
                ))
            })?
        };
        return GraphDocument::from_mfg_with_syntax(
            &source,
            &options.inputs,
            &options.maps,
            requested_syntax,
        )
        .map_err(|error| {
            let source = if path == "-" {
                "stdin".into()
            } else {
                path.display().to_string()
            };
            GraphRequestError(format!("graph document {source}: {error}"))
        });
    }

    let expression = options
        .video_filter
        .as_deref()
        .or(options.filter_complex.as_deref())
        .ok_or_else(|| {
            GraphRequestError(
                "filtergraph requires -vf, -filter-complex, or --filter-complex-file".into(),
            )
        })?;
    parse_inline_document(
        options,
        expression,
        requested_syntax.unwrap_or(Syntax::Ffmpeg),
    )
}

/// Parses an inline graph with the same input bindings and output maps as the invocation.
pub(crate) fn parse_inline_document(
    options: &GraphOptions,
    expression: &str,
    syntax: Syntax,
) -> Result<GraphDocument, GraphRequestError> {
    let graph = filtergraph::parse(
        &options.inputs,
        expression,
        syntax,
        &options.maps,
        options.video_filter.is_some(),
    )
    .map_err(|error| GraphRequestError(error.to_string()))?;
    Ok(GraphDocument::from_filter_graph(graph))
}
