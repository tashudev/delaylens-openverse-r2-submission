"""Bounded request input and security response headers; no user input in validation response."""
from starlette.responses import JSONResponse
from starlette.datastructures import MutableHeaders
class RequestGuard:
    # JSON contains CSV text, with up to ~1.2M chars for custom local training.
    MAX_BODY=2_500_000
    def __init__(self,app):self.app=app
    async def __call__(self,scope,receive,send):
        if scope['type']!='http':return await self.app(scope,receive,send)
        async def secured(message):
            if message['type']=='http.response.start':
                headers=MutableHeaders(scope=message)
                headers['X-Content-Type-Options']='nosniff'
                headers['Referrer-Policy']='no-referrer'
                headers['X-Frame-Options']='DENY'
                headers['Permissions-Policy']='camera=(), microphone=(), geolocation=()'
                # Existing audited single HTML uses inline JS and CSS; no remote fetch/script dependencies.
                headers['Content-Security-Policy']="default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
                if scope.get('path','').startswith('/api/custom/'):
                    headers['Cache-Control']='no-store'
            await send(message)
        if scope.get('method') not in ('POST','PUT','PATCH'):
            return await self.app(scope,receive,secured)
        header_map=dict(scope.get('headers',[]));declared=header_map.get(b'content-length')
        if declared is not None:
            try:oversized=int(declared)>self.MAX_BODY
            except ValueError:oversized=True
            if oversized:return await JSONResponse({'detail':'Request exceeds safe payload limits.'},status_code=413)(scope,receive,secured)
        body=bytearray()
        while True:
            msg=await receive()
            if msg['type']=='http.disconnect':return
            if msg['type']!='http.request':continue
            body.extend(msg.get('body',b''))
            if len(body)>self.MAX_BODY:return await JSONResponse({'detail':'Request exceeds safe payload limits.'},status_code=413)(scope,receive,secured)
            if not msg.get('more_body',False):break
        sent=False
        async def replay():
            nonlocal sent
            if not sent:
                sent=True
                return {'type':'http.request','body':bytes(body),'more_body':False}
            return await receive()
        return await self.app(scope,replay,secured)
