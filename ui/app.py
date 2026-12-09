"""Local Gradio UI with persistent chats and explicit capability boundaries."""
from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path

os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')
import gradio as gr

from mcp_server.agent import ToolCallingAgent
from ui.backend import (PipelineCancelled, StagingPipeline, _close_async_resource,
                        inspect_api, require_staging, stage_pdf, streaming_capability)
from ui.store import ChatStore


async def _ask(question: str, **settings):
    require_staging()
    agent = ToolCallingAgent()
    try:
        await agent.start()
        return await agent.ask(question, **settings)
    finally:
        await _close_async_resource(agent)


def answer(question: str, history):
    if not question or not question.strip():
        return 'Please enter a question.'
    return _run_async(lambda: _ask(question))


def _run_async(factory):
    return asyncio.run(factory())


def history_view(store, ident):
    messages = []
    sources = []
    for question, result, status in store.turns(ident):
        messages.extend([{'role': 'user', 'content': question},
                         {'role': 'assistant', 'content': result.get('answer', '')}])
        sources = result.get('sources', [])
    return messages, sources


def create_app(data_dir=None):
    root = Path(data_dir or os.getenv('RAG_UI_DATA_DIR', 'data/staging/ui'))
    store = ChatStore(root / 'chats.sqlite3')
    pipeline = StagingPipeline(root, store,
                               collection=os.getenv('RAG_UI_COLLECTION', 'pdf_knowledge_base_staging'))
    with gr.Blocks(title='PDF Knowledge Base') as app:
        gr.Markdown('# PDF Knowledge Base\nLocal persistent chats · buffered responses (no token streaming). '
                    'History is saved for viewing; the agent currently receives only the current question.')
        selected = gr.State(None)
        with gr.Row():
            chats = gr.Dropdown(label='Saved chats', choices=store.chats())
            new = gr.Button('New chat')
            title = gr.Textbox(label='Chat name')
            rename = gr.Button('Rename')
            delete = gr.Button('Delete chat')
            clear_all = gr.Button('Clear all chat history', variant='stop')
        pending_action = gr.State(None)
        with gr.Group(visible=False) as confirm_box:
            confirm_message = gr.Markdown()
            with gr.Row():
                confirm_yes = gr.Button('Confirm permanent deletion', variant='stop')
                confirm_no = gr.Button('Cancel')
        with gr.Tabs():
            with gr.Tab('Chat'):
                chatbot = gr.Chatbot(label='Conversation', buttons=['copy'],
                                     latex_delimiters=[{'left': '$$', 'right': '$$', 'display': True},
                                                       {'left': '$', 'right': '$', 'display': False},
                                                       {'left': '\\[', 'right': '\\]', 'display': True}])
                rtl = gr.Checkbox(label='Right-to-left text', value=False)
                question = gr.Textbox(label='Question', lines=3)
                with gr.Row():
                    send = gr.Button('Send', variant='primary')
                    stop = gr.Button('Stop waiting')
                    regenerate = gr.Button('Regenerate last question')
                status = gr.Markdown('Ready. Stop discards the pending response; backend work may continue.')
                with gr.Row():
                    feedback_up = gr.Button('👍 Correct')
                    feedback_down = gr.Button('👎 Needs review')
                    citation = gr.Dropdown(label='Jump to citation', choices=[], interactive=True)
                    citation_go = gr.Button('Open citation')
                gr.Markdown('### Sources from the latest answer')
                sources = gr.JSON(value=[], label='Source records (separate from answer)')
            with gr.Tab('Settings'):
                gr.Markdown('Settings are enabled only after inspecting the MCP tool schema. '
                            'Staging environment variables are inherited by the MCP process.')
                inspect = gr.Button('Inspect MCP capabilities')
                document = gr.Dropdown(label='Document — unavailable until inspected', choices=[], interactive=False)
                mode = gr.Dropdown(label='Answer mode — unavailable until inspected',
                                   choices=['pdf_first'], value='pdf_first', interactive=False)
                profile = gr.Dropdown(label='Profile — unavailable until inspected',
                                      choices=['balanced'], value='balanced', interactive=False)
                provider = gr.Dropdown(label='Provider', choices=[os.getenv('MCP_LLM_PROVIDER', 'ollama')],
                                       value=os.getenv('MCP_LLM_PROVIDER', 'ollama'))
                model = gr.Textbox(label='Model (persistent UI preference)', value=os.getenv('MCP_LLM_MODEL', ''))
                stream = gr.Checkbox(label='Stream response when provider supports it', value=False, interactive=False)
                stream_reason = gr.Markdown('Streaming capability is unknown until inspection.')
                capabilities = gr.JSON(label='MCP capabilities / unavailable reason')
            with gr.Tab('PDF upload'):
                upload = gr.File(label='Local PDF (maximum 50 MiB)', file_types=['.pdf'], type='filepath')
                stage = gr.Button('Save to staging uploads')
                upload_status = gr.Textbox(label='Upload status', interactive=False)
                process = gr.Button('Process / index in staging', variant='primary')
                cancel_ingest = gr.Button('Cancel ingestion')
                extractor = gr.Dropdown(label='Extractor', choices=['mineru', 'docling', 'hybrid'], value='mineru')
                ingest_status = gr.JSON(label='Ingestion progress / recovery')
            with gr.Tab('Dashboard'):
                refresh = gr.Button('Refresh measured counters')
                metrics = gr.JSON(value=store.metrics(), label='Stored UI measurements')

        def load(ident):
            messages, refs = history_view(store, ident)
            return ident, messages, refs

        def new_chat():
            ident = store.new()
            return gr.update(choices=store.chats(), value=ident), ident, [], [], 'New chat created.'

        def rename_chat(ident, name):
            if not ident:
                return gr.update(), 'Select a chat first.'
            try:
                store.rename(ident, name)
                return gr.update(choices=store.chats(), value=ident), 'Renamed.'
            except ValueError as exc:
                return gr.update(), str(exc)

        def request_delete(ident):
            if not ident:
                return None, gr.update(visible=False), '', 'Select a chat first.'
            return ('delete', ident), gr.update(visible=True), (
                '### Confirm permanent deletion\n\n'
                'This removes the selected conversation and its stored turns. '
                'Uploaded PDFs, vectors, embeddings, feedback, and models are not deleted.'
            ), 'Waiting for deletion confirmation.'

        def request_clear_all():
            return 'clear_all', gr.update(visible=True), (
                '### Confirm clearing all chat history\n\n'
                '**This permanently removes every saved conversation and its turns.** '
                'Uploaded PDFs, Qdrant vectors, embeddings, feedback, and model files are not deleted.'
            ), 'Waiting for deletion confirmation.'

        def cancel_confirmation():
            return None, gr.update(visible=False), '', 'Deletion cancelled.'

        def confirm_deletion(action, ident):
            if action == 'delete':
                chat_id = ident[1] if isinstance(ident, tuple) else ident
                if chat_id:
                    store.delete(chat_id)
                message = 'Chat permanently deleted.'
            elif action == 'clear_all':
                store.clear_all()
                message = 'All chat history permanently cleared.'
            else:
                return (gr.update(), ident, gr.update(), gr.update(),
                        'No pending deletion.', None, gr.update(visible=False))
            return (gr.update(choices=store.chats(), value=None), None, [], [],
                    message, None, gr.update(visible=False))

        async def submit(text, ident, doc, answer_mode, selected_profile, selected_model=None, selected_provider=None):
            if not text or not text.strip():
                yield gr.update(), ident, gr.update(), gr.update(), 'Please enter a question.'
                return
            if not ident:
                ident = store.new(text.strip()[:60])
            store.save_settings(ident, document=doc or None, answer_mode=answer_mode,
                                model=selected_model or None, provider=selected_provider or None)
            messages, refs = history_view(store, ident)
            yield gr.update(choices=store.chats(), value=ident), ident, messages + [
                {'role': 'user', 'content': text}], refs, 'Waiting for buffered response…'
            started = time.monotonic()
            try:
                result = await _ask(text.strip(), document=doc or None,
                                    answer_mode=answer_mode, profile=selected_profile, structured=True)
                if not isinstance(result, dict) or not isinstance(result.get('answer'), str):
                    raise RuntimeError('Structured agent API is unavailable.')
                store.save(ident, text, result, time.monotonic() - started)
                note = 'Complete (buffered response).'
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                store.save(ident, text, {'answer': f'Unavailable: {exc}', 'sources': []},
                           time.monotonic() - started, 'error')
                note = 'Request failed; details saved in chat.'
            messages, refs = history_view(store, ident)
            yield gr.update(choices=store.chats(), value=ident), ident, messages, refs, note

        async def retry(ident, doc, answer_mode, selected_profile, selected_model=None, selected_provider=None):
            turns = store.turns(ident)
            if not turns:
                yield gr.update(), ident, gr.update(), gr.update(), 'No previous question to regenerate.'
                return
            async for result in submit(turns[-1][0], ident, doc, answer_mode, selected_profile,
                                       selected_model, selected_provider):
                yield result

        async def inspect_settings():
            try:
                props = await inspect_api()
                def dropdown(name, default):
                    spec = props.get(name, {})
                    values = spec.get('enum')
                    if not values:
                        values = next((v['enum'] for v in spec.get('anyOf', []) if 'enum' in v), None)
                    # MCP's JSON schema may expose a supported option with a
                    # default but no enum. Keep the known local API choices
                    # usable instead of treating that schema as unavailable.
                    known = {'answer_mode': ['pdf_only', 'pdf_first', 'general'],
                             'profile': ['fast', 'balanced', 'high_accuracy']}
                    choices = values or known.get(name, [default])
                    supported = name in props
                    selected = default if default in choices else choices[0]
                    return gr.update(choices=choices, value=selected,
                                     interactive=supported,
                                     label=name + ('' if supported else ' — unavailable in API'))
                docs = sorted({path.stem for path in pipeline.manifests.glob('*.json')})
                capability = streaming_capability()
                return (gr.update(choices=docs, value=docs[0] if docs else None,
                                  interactive='document' in props,
                                  label='Document' if 'document' in props else 'Document — unavailable in MCP API'),
                        dropdown('answer_mode', 'pdf_first'), dropdown('profile', 'balanced'),
                        gr.update(interactive=capability['supported']), capability['reason'],
                        {**props, 'streaming': capability})
            except Exception as exc:
                return (gr.update(interactive=False), gr.update(interactive=False),
                        gr.update(interactive=False), gr.update(interactive=False),
                        f'Streaming unavailable: {exc}', {'unavailable': str(exc)})

        def citations_view(refs):
            choices = []
            for item in refs or []:
                label = item.get('citation') or item.get('chunk_id') or 'source'
                if label not in choices:
                    choices.append(label)
            return gr.update(choices=choices, value=choices[0] if choices else None)

        def provider_capability(selected_provider):
            capability = streaming_capability(selected_provider)
            return (gr.update(interactive=capability['supported']),
                    capability['reason'])

        def record_feedback(ident, category, refs):
            if not ident:
                return 'Select a chat before sending feedback.'
            turns = store.turns(ident)
            question_text = turns[-1][0] if turns else ''
            ids = [item.get('chunk_id') for item in (refs or []) if item.get('chunk_id')]
            store.add_feedback(ident, question_text, ids, category)
            return f'Feedback saved: {category}.'

        async def process_upload(path, selected_extractor):
            if not path:
                return {'status': 'error', 'message': 'Select a PDF first.'}
            try:
                return await asyncio.to_thread(pipeline.run, path, extractor=selected_extractor)
            except PipelineCancelled as exc:
                return {'status': 'cancelled', 'message': str(exc)}
            except Exception as exc:
                return {'status': 'error', 'message': str(exc)}

        def cancel_upload(report):
            if isinstance(report, dict) and report.get('job_id'):
                pipeline.cancel(report['job_id'])
                return {**report, 'status': 'cancelling'}
            return {'status': 'idle', 'message': 'No active ingestion job.'}

        outputs = [chats, selected, chatbot, sources, status]
        chats.change(load, chats, [selected, chatbot, sources])
        new.click(new_chat, outputs=outputs)
        rename.click(rename_chat, [selected, title], [chats, status])
        delete.click(request_delete, selected,
                     [pending_action, confirm_box, confirm_message, status])
        clear_all.click(request_clear_all, outputs=[pending_action, confirm_box, confirm_message, status])
        confirm_yes.click(confirm_deletion, [pending_action, selected],
                          outputs=outputs + [pending_action, confirm_box])
        confirm_no.click(cancel_confirmation,
                         outputs=[pending_action, confirm_box, confirm_message, status])
        args = [question, selected, document, mode, profile, model, provider]
        event = send.click(submit, args, outputs)
        enter = question.submit(submit, args, outputs)
        redo = regenerate.click(retry, [selected, document, mode, profile, model, provider], outputs)
        stop.click(lambda ident: (*history_view(store, ident), 'Stopped waiting. Backend work may continue.'),
                   selected, [chatbot, sources, status], cancels=[event, enter, redo], queue=False)
        rtl.change(lambda value: gr.update(rtl=value), rtl, chatbot)
        inspect.click(inspect_settings, outputs=[document, mode, profile, stream, stream_reason, capabilities])
        provider.change(provider_capability, provider, [stream, stream_reason])
        stage.click(lambda path: stage_pdf(path, root / 'uploads'), upload, upload_status)
        process.click(process_upload, [upload, extractor], ingest_status)
        cancel_ingest.click(cancel_upload, ingest_status, ingest_status)
        sources.change(citations_view, sources, citation)
        feedback_up.click(lambda ident, refs: record_feedback(ident, 'correct_answer', refs),
                          [selected, sources], status)
        feedback_down.click(lambda ident, refs: record_feedback(ident, 'incomplete_answer', refs),
                            [selected, sources], status)
        citation_go.click(lambda value: f'Citation selected: {value or "none"}. See source records above.', citation, status)
        refresh.click(store.metrics, outputs=metrics)
    return app


if __name__ == '__main__':
    create_app().queue().launch(server_name='127.0.0.1', server_port=int(os.getenv('GRADIO_SERVER_PORT', '7861')), share=False)
